from common import *
print(len(der),len(ant),len(per),len(syn),len(att))
i=np.flatnonzero((pos=='a')&said); nq=(P[i][:,:448]!=0).sum(1); print('adj with 0,1,2+ qualities',[(nq==0).mean().round(3),(nq==1).mean().round(3),(nq>1).mean().round(3)])
i=np.flatnonzero((pos=='r')&said); nq=(P[i][:,:448]!=0).sum(1); print('adv with 0 qualities',(nq==0).mean())
i=np.flatnonzero((pos=='a')&said&(met>=5)); nq=(P[i][:,:448]!=0).sum(1); print('everyday adj 0',(nq==0).mean(), len(i))
U=unit(B)
def brk(a,b_):
  a,b_=at[a],at[b_]; c=U[a]*U[b_]; o=np.argsort(-abs(c))[:7]; print(M[a],M[b_],'cos %.2f = quals %.2f + kinds %.2f'%(c.sum(),c[:448].sum(),c[448:].sum()), 'n quals',(P[a,:448]!=0).sum(),(P[b_,:448]!=0).sum(), 'kind share',(U[a,448:]**2).sum().round(2),(U[b_,448:]**2).sum().round(2),[(DN[j],round(float(P[a,j]),1),round(float(P[b_,j]),1)) for j in o])
names=lambda w:[(M[x],c,Nm[M[x]].definition()[:45]) for x,c in words[w]]
for w in ('blue','light','bat','happy'): print(w,names(w)[:30])
A=lambda s: s if s in at else s.replace('.a.','.s.')
for p in (('blue.s.01','blue.n.01'),('brown.s.01','brown.n.01'),('run.v.01','run.n.01'),('happy.a.01','sad.a.01'),('happy.a.01','happiness.n.01'),('hot.a.01','cold.a.01'),('hot.a.01','heat.n.01'),('big.a.01','small.a.01') if 'big.a.01' in at else ('large.a.01','small.a.01')):
  brk(A(p[0]),A(p[1]))
pp=lambda E,pa,pb:[(x,y) if pos[x]==pa else (y,x) for x,y in E if {pos[x],pos[y]}=={pa,pb} and said[x] and said[y]]
for nm,E in (('adj-noun der',pp(der,'a','n')),('verb-noun der',pp(der,'v','n')),('adj-verb der',pp(der,'a','v')),('adv-adj pert',pp(per,'r','a')),('adj opp',pp(ant,'a','a')),('noun opp',pp(ant,'n','n')),('verb opp',pp(ant,'v','v')),('adj similar',pp(syn,'a','a'))):
  E=np.array(E); c=U[E[:,0]]*U[E[:,1]]; q,k=c[:,:448].sum(1),c[:,448:].sum(1)
  sc=((P[E[:,0]][:,:448]*P[E[:,1]][:,:448])<-.25)
  told=((abs(P[E[:,0]][:,:448])>1)&(abs(P[E[:,1]][:,:448])>1)&sc).any(1)
  print(nm,len(E),'cos',(q+k).mean().round(3),'quals',q.mean().round(3),'kinds',k.mean().round(3),'| clear opposite sides of some quality (both>1)',told.mean().round(2), '| no shared nonzero quality',(c[:,:448]==0).all(1).mean().round(3))
