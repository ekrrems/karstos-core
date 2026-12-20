"""Checks the comparison rules, the file reader and the aisle rule on small made-up cases:  python cctv/test_report.py"""
import sys,tempfile,os;sys.path.insert(0,'cctv')
from report import compare,read_wms,aisles
L=lambda i,s,**k:{'id':i,'status':s,'kind':'rack',**k}
w={'a':{'occupied':True,'article':'x','quantity':'3'},'b':{'occupied':False,'article':'','quantity':''},'c':{'occupied':True,'article':'','quantity':''},'d':{'occupied':False,'article':'','quantity':''},'e':{'occupied':True,'article':'','quantity':''},'z':{'occupied':True,'article':'','quantity':''}}
r={o['id']:o['kind'] for o in compare([L('a','empty'),L('b','full'),L('c','full'),L('d','empty'),L('e','check'),L('f','full'),L('g','empty'),L('h','full',leads=False)],w)}
assert r=={'a':'missing','b':'unbooked','c':'ok','d':'ok','e':'unsure','f':'unknown','z':'unsure'},r
def f(t):
    p=tempfile.mktemp(suffix='.csv');open(p,'w').write(t);return p
assert read_wms(f('\ufeff# note\nlocation,occupied\nA1,ja\nA2,Leer\n'))=={'A1':{'occupied':True,'article':'','quantity':''},'A2':{'occupied':False,'article':'','quantity':''}}
for bad in('loc,occ\nA,yes\n','location,occupied\nA,maybe\n'):
    try:read_wms(f(bad));raise AssertionError('accepted bad file')
    except SystemExit as e:print('refused:',str(e).split(': ',1)[1])
plan={'aisles':[{'name':'A','along':'y','x':[0,3],'y':[0,10]}],'needed_width':2.0}
box=lambda i,b,**k:{'id':i,'kind':'floor','status':'full','box':b+[0,1],**k}
o=aisles(plan,[box('side',[0,.8,4,5]),box('middle',[1.2,2,4,5]),box('outside',[4,5,4,5]),box('twin',[0,.8,4,5],leads=False)])
assert [(x['id'],x['free'],x['blocked']) for x in o]==[('middle',1.2,True),('side',2.2,False)],o
print('rules ok')
