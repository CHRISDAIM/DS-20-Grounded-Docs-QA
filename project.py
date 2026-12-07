import re
import numpy as np
import json
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from common import download, save, load

MODULES='csv pathlib json re datetime sqlite3 hashlib logging'.split()
SAMPLE='How can I create a reader for tabular comma-separated values?'
TOKEN=re.compile(r'[a-zA-Z0-9_]+')

def ingest():
    chunks=[]
    for name in MODULES:
        url=f'https://raw.githubusercontent.com/python/cpython/v3.13.0/Doc/library/{name}.rst'
        content=download(url,name+'.rst').read_text()
        lines=content.splitlines()
        for match in re.finditer(r'(?m)^\s*\.\. (?:class|function|method|data):: ([a-zA-Z][\w.]*)[^\n]*\n',content):
            key=match.group(1).rstrip('.')
            excerpt=[]
            for line in content[match.end():].splitlines()[:27]:
                if re.match(r'^\s*\.\. (?:class|function|method|data)::',line):
                    break
                if line.strip():
                    excerpt.append(line.strip())
            body=' '.join(excerpt)[:1400]
            if len(body)<65:
                continue
            anchor=key if '.' in key or key==name else f'{name}.{key}'
            filename=f'https://docs.python.org/3.13/library/{name}.html#{anchor}'
            chunks.append(dict(module=name,key=key,body=body,url=filename))
    return chunks

def index(chunks):
    v=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),stop_words='english')),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2))])
    x=v.fit_transform([f'{c["module"]} {c["key"]} {c["key"]} {c["body"]}' for c in chunks])
    return chunks,v,x

def rank(q, state, method):
    chunks,v,x=state
    if method=='hybrid':
        s=(x@v.transform([q]).T).toarray().ravel()/2
    else:
        query=set(TOKEN.findall(q.lower()))
        sets=[set(TOKEN.findall(f'{c["module"]} {c["key"]} {c["body"]}'.lower())) for c in chunks]
        s=np.array([len(z&query)/max(len(z|query),1) for z in sets])
    return s,np.argsort(-s,kind='stable')

def train():
    state=index(ingest())
    chunks,_,_=state
    data=json.load(open('benchmark.json',encoding='utf-8'))
    results={}
    for method in ['jaccard','hybrid']:
        rr=[]
        for q,module,key in data['answerable']:
            _,order=rank(q,state,method)
            hit=[i+1 for i,idx in enumerate(order) if (module,key)==(chunks[idx]['module'],chunks[idx]['key'])]
            rr.append(1/min(hit) if hit else 0.)
        results[method]=dict(mrr=float(np.mean(rr)),recall_at_1=float(np.mean(np.array(rr)==1)),recall_at_3=float(np.mean(np.array(rr)>=1/3)))
    save(state)
    return dict(indexed=len(chunks),modules=MODULES,answerable=len(data['answerable']),unanswerable=len(data['unanswerable']),unanswerable_abstentions=sum(not reply(q,state)['sources'] for q in data['unanswerable']),results=results)

def reply(text,state):
    chunks,_,_=state
    s,order=rank(text,state,'hybrid')
    if not s[order[0]]>=.15:
        return {'answer':'Not enough support in these indexed documents.', 'sources':[]}
    z=chunks[order[0]]
    return {'answer':z['body'],'method':'verbatim excerpt','retrieval_score':float(s[order[0]]),'sources':[z['url']]}

def predict(text):
    return reply(text,load())
