# Customer Voice Intelligence
## NLP & Topic Modelling Pipeline — Amazon Fine Food Reviews

An end-to-end text analytics pipeline that processes ~50,000 customer 
reviews to extract sentiment patterns, discover latent discussion themes 
using LDA topic modelling, and generate structured business recommendations 
— motivated by the challenge of translating unstructured customer feedback 
into actionable commercial insight.

---

## Problem

Retail and FMCG organisations collect millions of customer reviews but 
lack systematic tools to surface the themes driving positive and negative 
sentiment at scale. Manual analysis is not feasible. This pipeline 
automates that process: from raw review text to labelled topics and 
prioritised business recommendations.

---

## Dataset

**Amazon Fine Food Reviews** — 568,454 reviews spanning 2002–2012.  
Source: [Kaggle — Stanford Network Analysis Project](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)  
Working sample: 49,942 reviews (stratified by star rating, 10,000 per class).

---

## Pipeline

1. **Data cleaning** — HTML tag removal, punctuation stripping, stopword 
   filtering with custom domain-specific additions
2. **Sentiment labelling** — star rating ground truth (4–5 = Positive, 
   3 = Neutral, 1–2 = Negative)
3. **VADER sentiment analysis** — rule-based NLP scorer applied independently; 
   agreement rate compared against star rating labels
4. **LDA topic modelling** — run separately on positive and negative corpora 
   to surface distinct themes; CountVectorizer with bigram support
5. **Business recommendations** — structured insight output per topic, 
   framed for commercial decision-making

---

## Results

| Metric | Value |
|---|---|
| Reviews analysed | 49,942 |
| Positive sentiment | 40.0% |
| Negative sentiment | 40.0% |
| VADER–Star Rating agreement | 53.3% |
| LDA topics extracted | 5 positive + 5 negative |

**Key finding:** VADER achieved only 53.3% agreement with star-rating 
ground truth — marginally above random chance for a three-class problem. 
This is consistent with VADER's known limitations on longer, hedged 
consumer review text compared to its original social media context. 
A fine-tuned transformer (e.g. DistilBERT on SST-2) would be the 
recommended next step for production deployment.

**Topic finding:** LDA identified distinct positive themes around taste, 
beverages, and price-convenience, and negative themes around order 
fulfilment, pet food quality, and taste disappointment. The dataset 
contains a mix of human and pet food reviews — a data quality consideration 
that affected topic separation and would require category filtering in 
a production pipeline.

---

## Visualisations

![EDA](01_eda.png)
*Rating distribution, sentiment breakdown, review volume over time, 
VADER vs star rating agreement, review length by sentiment, sentiment trend by year.*

![Topic Modelling](02_topics.png)
*LDA word clouds — top keywords per topic, separated by positive and negative corpora.*

![Business Insight Summary](03_wordclouds.png)
*Aggregate voice of customer — positive vs negative theme word clouds.*

---

## Limitations

- **Artificial class balance:** Stratified sampling (10k per star rating) 
  does not reflect the real dataset distribution (~64% four and five star). 
  Findings should be interpreted in that context.
- **VADER performance:** Rule-based sentiment scoring underperforms on 
  nuanced food review language. A supervised classifier trained on this 
  domain would improve accuracy significantly.
- **Pet food contamination:** The dataset mixes human and pet food reviews. 
  Without category filtering, pet-related keywords surface in food topics.
- **Static snapshot:** Reviews span 2002–2012. Volume growth reflects 
  Amazon platform expansion, not food category trends.

---

## How to run

```bash
pip install -r requirements.txt
```

Download `Reviews.csv` from [Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) 
and place it in the same directory as the notebook.

```bash
jupyter notebook CustomerVoiceIntelligence.ipynb
```

---

## Author
Arhum Sameed — MSc Business Analytics, Queen's University Belfast  
[LinkedIn](your-linkedin-url)
