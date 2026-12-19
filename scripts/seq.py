from audit import *
D=Path('datasets/deep_learning')
p=pd.read_parquet('datasets/splits/seq2seq.parquet')
def tokenize(x):
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]",x.casefold())

counts=Counter()
fields=['product_title','description_text']
for field in fields:
    for s in p.loc[p.split=='train',field]:
        counts.update(tokenize(s))
vocab={'<PAD>':0,'<UNK>':1,'<BOS>':2,'<EOS>':3}
vocab.update({k:i+4 for i,(k,n) in enumerate(counts.most_common(39996)) if n>=2})
(D/'seq_vocab.json').write_text(json.dumps(vocab,ensure_ascii=False),encoding='utf8')
for split,g in p.groupby('split'):
    data={'product':g.parent_asin.to_numpy(dtype='U10')}
    for field,length in zip(fields,[64,384]):
        X=np.zeros((len(g),length),dtype='int32')
        for i,s in enumerate(g[field]):
            ids=[2]+[vocab.get(w,1) for w in tokenize(s)[:length-2]]+[3]
            X[i,:len(ids)]=ids
        data[field]=X
    np.savez(D/f'seq_{split}.npz',**data)
    print(split,len(g),len(vocab))
