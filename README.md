# ir_project
# Wikipedia Search Engine

This is a search engine for all of English Wikipedia (6,348,910 articles). It gets a query and returns the most relevant articles, using the text of the articles, their titles, the anchor text of links, PageRank and page views.

## How it works

The project has two parts:

1. **Building the indexes (once).** We go over all of Wikipedia with Spark on a GCP cluster, and save the indexes to a Google Storage bucket.
2. **Searching (for every query).** A Flask app reads only the lists of the query words from the indexes, scores the articles and returns the best ones.

## Files

| File | What it does |
|---|---|
| `search_frontend.py` | The search engine. A Flask app with six methods (see below) |
| `inverted_index_gcp.py` | Staff code. The `InvertedIndex` class, for writing and reading an index |
| `ir_project_index_cluster.ipynb` | Builds all the indexes with Spark, on a Dataproc cluster |
| `ir_project_dev.ipynb` | Development and experiments: first on one Wikipedia file, and then on all of Wikipedia |
| `queries_train.json` | Staff file. 30 queries with their relevant articles, for evaluation |

## The search methods

| Method | How it ranks |
|---|---|
| `/search` | Our best engine. Combines all the scores below with weights |
| `/search_body` | Cosine similarity with tf-idf on the text of the articles. Returns up to 100 results |
| `/search_title` | Number of different query words in the title. Returns all the results |
| `/search_anchor` | Number of different query words in the links to the article. Returns all the results |
| `/get_pagerank` | Returns the PageRank of a list of article ids |
| `/get_pageview` | Returns the number of page views in August 2021 of a list of article ids |

Examples:

```
http://SERVER_IP:8080/search?query=ancient+egypt
```

```python
import requests
requests.post('http://SERVER_IP:8080/get_pagerank', json=[874, 23294])
```

## The data we save

All the files are in our Google Storage bucket:

| Name | What is inside |
|---|---|
| `title_index/`, `anchor_index/`, `body_index/` | For every word, the articles it appears in and how many times (tf). `index.pkl` says in which file each word is saved |
| `id2title.pkl` | A dict of article id -> title |
| `doc_info.pkl` | A dict of article id -> (norm for the cosine similarity, number of words) |
| `pr/` | PageRank of every article |
| `pageviews/` | Page views of every article in August 2021 |

## Main parts of the code

**Tokenizer.** The staff's tokenizer from assignment 3 (GCP part), with their stopwords and without stemming. We use the same one for the articles and for the queries.

**Building an index** (`build_index`). Counts the words in every article, collects the list of articles for each word, splits the words into 124 groups and writes every group to files. In the body index we remove words that appear in 50 articles or less.

**Anchor text** (`collect_anchor_words`). The words of a link belong to the page that the link goes to, and not to the page it is in.

**Body search** (`score_body`). Every word gets a tf-idf weight. We calculate the norm of every article before (when we build the indexes), so a search only has to divide by it.

**Combined search** (`search_results`). Takes the best 1000 articles from the title, anchor and body searches, and adds up their scores with PageRank and page views. Every score has a weight. We chose the weights with 3-fold cross validation on the training queries.

**Making it faster** (`read_postings`, `best_places`). At first we went over the articles of every word in a loop, and it was slow. Now every article has a fixed place in numpy arrays, so we read the whole list of a word at once and calculate the scores of all its articles together. The results have the same quality in both versions.

## Results

Average on the 30 training queries, on all of Wikipedia:

| Version | Quality | Precision@10 |
|---|---|---|
| Anchor only | 0.080 | 0.167 |
| Body only (tf-idf, cosine) | 0.160 | 0.237 |
| Title only | 0.176 | 0.293 |
| Combined search | 0.356 (0.332 in cross validation) | 0.497 |

Quality is the harmonic mean of Precision@5 and F1@30.

## How to run

**Build the indexes:** open `ir_project_index_cluster.ipynb` with a PySpark kernel on a Dataproc cluster, upload `inverted_index_gcp.py` to `/home/dataproc`, change `DATA_PATH` and `BUCKET` in the first cell and run all the cells. It took us about 2 hours on a cluster with one master and two workers.

**Run the engine:** on a server with at least 16GB of memory (we used `e2-highmem-2`), put `search_frontend.py` and `inverted_index_gcp.py` in one folder, together with these files from the bucket: the three index folders, `id2title.pkl`, `doc_info.pkl`, `pageviews-202108-user.pkl` and the PageRank file as `pr.csv.gz`. Then run:

```
nohup python -c "import search_frontend; search_frontend.run(host='0.0.0.0', port=8080, debug=False)" > frontend.log 2>&1 &
```

Loading everything into memory takes a few minutes. The average time of `/search` on the training queries is 0.53 seconds.
