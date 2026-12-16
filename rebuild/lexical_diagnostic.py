"""Train-only TF-IDF controls to diagnose representational versus training limits."""
from pathlib import Path
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support
from train import save
from data import ROOT


def main():
    output=ROOT/'rebuild/search_results'
    records={p:[json.loads(line) for line in (ROOT/f'data/prepared/{p}.jsonl').read_text(encoding='utf-8').splitlines()] for p in ['train','val']}
    texts={p:[r['review'] for r in rows] for p,rows in records.items()}
    labels={p:np.array([r['label'] for r in rows]) for p,rows in records.items()}
    results=[]
    for ngrams in [(1,2),(2,3)]:
        vectorizer=TfidfVectorizer(analyzer='char',ngram_range=ngrams,min_df=2,max_features=30000,sublinear_tf=True)
        train=vectorizer.fit_transform(texts['train']);val=vectorizer.transform(texts['val'])
        model=LogisticRegression(C=1.0,max_iter=500,random_state=42)
        model.fit(train,labels['train']);pred=model.predict(val)
        p,r,f,_=precision_recall_fscore_support(labels['val'],pred,average='binary',zero_division=0)
        result=dict(model='Character TF-IDF + LogisticRegression',ngram_range=ngrams,train_only_fit=True,
                    input='Full original review; no 40-token truncation; not a matched Transformer ablation',
                    features=len(vectorizer.vocabulary_),accuracy=float(accuracy_score(labels['val'],pred)),
                    precision=float(p),recall=float(r),f1=float(f),macro_f1=float(f1_score(labels['val'],pred,average='macro')),
                    test_evaluated=False)
        results.append(result);print(result,flush=True)
    save(output/'lexical_diagnostic.json',results)


if __name__=='__main__':main()
