from flask import Flask, request, jsonify

class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

# ===== our code, from the DEV notebook =====

import re
import math
import pickle
from collections import Counter
from contextlib import closing
import numpy as np
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
import pandas as pd
from inverted_index_gcp import InvertedIndex, MultiFileReader

# None means that we read the files from the disk of the server, and not from the bucket
BUCKET_NAME = None

# common words that don't help the search, same lists as in assignment 3
english_stopwords = frozenset(stopwords.words('english'))
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]
all_stopwords = english_stopwords.union(corpus_stopwords)

# a word can be 3 to 25 characters, and can have ' or - in the middle (like don't)
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)


def tokenize(text):
    '''
    Gets: text - a string (a title, an article or a query)
    Does: splits it into lowercase words and throws away the stopwords
    Returns: a list of the words that are left, in the same order
    '''
    # finditer gives match objects, so we need group() to get the word itself
    tokens = [t.group() for t in RE_WORD.finditer(text.lower())]
    return [t for t in tokens if t not in all_stopwords]


def load_pickle(path):
    '''
    Gets: path - where the file is on the disk of the server
    Does: reads the file and turns it back into a python object
    Returns: the object we saved, for example a dict
    '''
    with open(path, 'rb') as f:
        return pickle.load(f)


# load everything once, when the server starts
id2title = load_pickle('id2title.pkl')
title_index = InvertedIndex.read_index('title_index', 'index', BUCKET_NAME)
anchor_index = InvertedIndex.read_index('anchor_index', 'index', BUCKET_NAME)
body_index = InvertedIndex.read_index('body_index', 'index', BUCKET_NAME)
doc_info = load_pickle('doc_info.pkl')
N = len(doc_info)

# the file has no header, so we name the columns ourselves
pr_df = pd.read_csv('pr.csv.gz', names=['id', 'pagerank'])
ids = pr_df['id'].tolist()
scores = pr_df['pagerank'].tolist()
pagerank = dict(zip(ids, scores))
wid2pv = load_pickle('pageviews-202108-user.pkl')

# the biggest values we have, so we can divide by them
max_pr = math.log10(1 + max(pagerank.values()))
max_views = math.log10(1 + max(wid2pv.values()))

# every article gets a place in the arrays, sorted by id
all_ids = np.array(sorted(id2title))
max_id = all_ids[-1]
# article id -> its place, and -1 if there is no article with this id
place_of_id = np.full(max_id + 1, -1)
place_of_id[all_ids] = np.arange(N)

# the norm, pagerank and views of every article, by its place
id_list = all_ids.tolist()
norms = np.array([doc_info[i][0] for i in id_list])
pr_scores = np.array([pagerank.get(i, 0) for i in id_list])
pr_scores = np.log10(1 + pr_scores) / max_pr
view_scores = np.array([wid2pv.get(i, 0) for i in id_list])
view_scores = np.log10(1 + view_scores) / max_views

# how important each score is, we chose it with cross validation
weights = {'body': 1, 'title': 0.5, 'anchor': 0.2, 'pr': 0.1, 'views': 1}

# in the files every article takes 6 bytes: 4 for the id and 2 for the tf
posting_type = np.dtype([('id', '>u4'), ('tf', '>u2')])


def read_postings(index, word):
    '''
    Gets: index - the index we search in
          word - one word of the query
    Does: reads the whole list of the word at once, without a loop
    Returns: the places of the articles that have the word, and their tf
    '''
    if word not in index.df:
        return np.array([], dtype=int), np.array([], dtype=int)

    with closing(MultiFileReader('.', BUCKET_NAME)) as reader:
        data = reader.read(index.posting_locs[word], index.df[word] * 6)
    postings = np.frombuffer(data, dtype=posting_type)

    # links can go to pages that are not articles, so we remove them
    postings = postings[postings['id'] <= max_id]
    places = place_of_id[postings['id']]
    is_article = places >= 0
    return places[is_article], postings['tf'][is_article]


def best_places(scores, k=None):
    '''
    Gets: scores - an array with the score of every article
          k - how many articles we want (None means all of them)
    Does: takes the articles with a score above 0 and sorts them
    Returns: their places, from best to worst
    '''
    found = np.nonzero(scores)[0]
    # the minus makes the biggest score come first
    # stable means that if it's equal, the smaller id comes first
    order = np.argsort(-scores[found], kind='stable')
    return found[order[:k]]


def add_titles(places):
    '''
    Gets: places - the places of the results, from best to worst
    Does: finds the id and the title of each one
    Returns: a list of (article id, title)
    '''
    results = []
    for doc_id in all_ids[places].tolist():
        results.append((str(doc_id), id2title[doc_id]))
    return results


def count_matching_words(query, index):
    '''
    Gets: query - the text the user searched for
          index - the index we search in
    Does: counts how many different query words each article has
    Returns: an array with the count of every article
    '''
    counts = np.zeros(N)
    # set removes repeated words, so each query word counts only once
    for word in set(tokenize(query)):
        places, tf = read_postings(index, word)
        # adds 1 to all the articles of this word together
        counts[places] += 1
    return counts


def idf(word):
    '''
    Gets: word - one word from the body index
    Does: checks how rare the word is
    Returns: a number, higher means that fewer articles have this word
    '''
    return math.log10(N / body_index.df[word])


def score_body(query):
    '''
    Gets: query - the text the user searched for
    Does: calculates the cosine similarity between the query and the articles
    Returns: an array with the score of every article
    '''
    scores = np.zeros(N)
    query_total = 0
    query_words = Counter(tokenize(query))

    for word, query_tf in query_words.items():
        # skip words that are not in the index
        if word not in body_index.df:
            continue
        word_idf = idf(word)
        query_weight = query_tf * word_idf
        query_total += query_weight ** 2

        places, tf = read_postings(body_index, word)
        scores[places] += query_weight * tf * word_idf

    # normalization, only for the articles that have a score
    found = np.nonzero(scores)[0]
    scores[found] = scores[found] / (norms[found] * math.sqrt(query_total))
    return scores


def title_results(query):
    '''
    Gets: query - the text the user searched for
    Does: finds the articles with a query word in the title and sorts them
    Returns: a list of (article id, title), from best to worst
    '''
    return add_titles(best_places(count_matching_words(query, title_index)))


def anchor_results(query):
    '''
    Gets: query - the text the user searched for
    Does: finds the articles with a query word in the links to them and sorts them
    Returns: a list of (article id, title), from best to worst
    '''
    return add_titles(best_places(count_matching_words(query, anchor_index)))


def body_results(query):
    '''
    Gets: query - the text the user searched for
    Does: scores the articles and takes the best 100
    Returns: a list of (article id, title), from best to worst
    '''
    return add_titles(best_places(score_body(query), 100))


def search_results(query):
    '''
    Gets: query - the text the user searched for
    Does: takes the best 1000 articles from each search, and adds up all
          their scores with the weights
    Returns: a list of the best 100 (article id, title)
    '''
    num_words = len(set(tokenize(query)))
    if num_words == 0:
        return []

    # part of the query words that we found, between 0 and 1
    title = count_matching_words(query, title_index) / num_words
    anchor = count_matching_words(query, anchor_index) / num_words
    body = score_body(query)

    # a set, because the same article can be in more than one search
    candidates = set()
    for scores in [title, anchor, body]:
        candidates.update(best_places(scores, 1000))
    places = np.array(sorted(candidates), dtype=int)

    final = weights['body'] * body[places]
    final += weights['title'] * title[places]
    final += weights['anchor'] * anchor[places]
    final += weights['pr'] * pr_scores[places]
    final += weights['views'] * view_scores[places]

    # the minus makes the biggest score come first
    order = np.argsort(-final)
    return add_titles(places[order[:100]])


def pagerank_scores(wiki_ids):
    '''
    Gets: wiki_ids - a list of article ids
    Does: looks up the pagerank score of each one
    Returns: a list of scores, in the same order as the ids
    '''
    results = []
    for wiki_id in wiki_ids:
        # if we don't have a score for a page, we give it 0
        score = pagerank.get(int(wiki_id), 0)
        results.append(score)
    return results


def pageview_counts(wiki_ids):
    '''
    Gets: wiki_ids - a list of article ids
    Does: looks up how many views each one had in august 2021
    Returns: a list of numbers, in the same order as the ids
    '''
    results = []
    for wiki_id in wiki_ids:
        # a page we don't know gets 0 views
        views = wid2pv.get(int(wiki_id), 0)
        results.append(views)
    return results


# ===== the methods of the app =====

@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is 
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the 
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use 
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # the combined search: body, title, anchor, pagerank and page views
    res = search_results(query)

    # END SOLUTION
    return jsonify(res)

@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the 
        staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. 

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # cosine similarity with tf-idf, only on the text of the articles
    res = body_results(query)

    # END SOLUTION
    return jsonify(res)

@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF 
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO 
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. For example, a document 
        with a title that matches two distinct query words will be ranked before a 
        document with a title that matches only one distinct query word, 
        regardless of the number of times the term appeared in the title (or 
        query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # by the number of different query words in the title
    res = title_results(query)

    # END SOLUTION
    return jsonify(res)

@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE ANCHOR TEXT of articles, ordered in descending order of the 
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page. 
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment 
        3 (GCP part) to do the tokenization and remove stopwords. For example, 
        a document with a anchor text that matches two distinct query words will 
        be ranked before a document with anchor text that matches only one 
        distinct query word, regardless of the number of times the term appeared 
        in the anchor text (or query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # by the number of different query words in the links to the article
    res = anchor_results(query)
    
    # END SOLUTION
    return jsonify(res)

@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs. 

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # look up the pagerank of every id, in the same order
    res = pagerank_scores(wiki_ids)

    # END SOLUTION
    return jsonify(res)

@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the 
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    # look up the views of every id, in the same order
    res = pageview_counts(wiki_ids)

    # END SOLUTION
    return jsonify(res)

def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=True)
