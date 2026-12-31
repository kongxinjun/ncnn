import csv,collections,sys
rows=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
cfg=sys.argv[2]; top=int(sys.argv[3]) if len(sys.argv)>3 else 20
sel=[r for r in rows if r['cfg']==cfg]
tot=collections.defaultdict(float)
for r in sel: tot[r['model'].split('@')[-1] if '@' in r['model'] else 'cnn']+=float(r['us'])
agg=collections.defaultdict(lambda:[0,0,0,set()])
for r in sel:
    st=r['model'].split('@')[-1] if '@' in r['model'] else 'cnn'
    p=dict(x.split('=',1) for x in r['params'].split() if '=' in x)
    sig=(st,r['type'],'k%s s%s g%s'%(p.get('1','?'),p.get('3','1'),p.get('7','1')) if r['type'].startswith(('Conv','Deconv')) else '',r['in'],r['out'])
    a=agg[sig]; us=float(r['us']); a[0]+=us; a[1]+=us*float(r['frac']); a[2]+=1; a[3].add(r['model'].split('/')[-1].split('.')[0].replace('_decoder',''))
out=sorted(((v[0]/tot[k[0]]*(1-min(v[1]/v[0],1)),k,v) for k,v in agg.items()),reverse=True)
for sc,k,v in out[:top]:
    print("%.4f\t%s\t%s\t%s\tin=%s\tout=%s\tus=%.0f\tshare=%.3f\tfrac=%.3f\tn=%d\t%s"%(sc,k[0],k[1],k[2],k[3],k[4],v[0],v[0]/tot[k[0]],v[1]/v[0],v[2],','.join(sorted(v[3]))[:50]))
