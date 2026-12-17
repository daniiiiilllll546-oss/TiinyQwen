"""Train a small reproducible byte RNN for the TiinyQwen API demo. Requires NumPy."""
import numpy as np,json
samples = [
'What is TiinyQwen?\nA C++20 inference runtime prototype for the Tiiny AI Pocket.',
'Where does it run?\nThe host tests run on CPU. The M50 still needs board validation.',
'What is the next step?\nTest the M50 on a Pocket board with the Houmo SDK.',
'Hello\nHello! This is a small byte model running locally.',
'What is speculative decoding?\nA draft model proposes tokens. The target checks them in one batch.',
'What is the demo?\nThis demo uses a tiny trained RNN to exercise the runtime.',
]
rng=np.random.default_rng(42)
V,H=257,80
E=rng.normal(0,.15,(V,H))
R=np.linalg.qr(rng.normal(size=(H,H)))[0]*.85
W=rng.normal(0,.1,(V,H))
data=np.array([list(x.encode())+[256]*(max(map(len,samples))+1-len(x)) for x in samples]).T
X=np.eye(V)[data[:-1]]
Y=np.eye(V)[data[1:]]
mask=(data[1:]!=256) | (data[:-1]!=256)
m=[0]*3
v=[0]*3
for epoch in range(250):
 states=[np.zeros((len(samples),H))]
 for x in X@E:
  states.append(np.tanh(x+states[-1]@R.T))
 h=np.stack(states[1:])
 scores=h@W.T
 scores-=scores.max(axis=-1,keepdims=True)
 probs=np.exp(scores)
 probs/=probs.sum(axis=-1,keepdims=True)
 grad=(probs-Y)*mask[:,:,None]
 dh=grad@W
 for i in range(len(h)-1,-1,-1):
  dh[i]*=1-h[i]**2
  if i: dh[i-1]+=dh[i]@R
 def outer(a,b):return a.reshape(-1,a.shape[-1]).T@b.reshape(-1,b.shape[-1])
 for i,(par,g) in enumerate([(E,outer(X,dh)),(R,outer(dh,np.stack(states[:-1]))),(W,outer(grad,h))]):
  m[i]=.9*m[i]+.1*g
  v[i]=.999*v[i]+.001*g*g
  par-=.007*m[i]/(np.sqrt(v[i])+1e-8)
 if epoch%25==0:print(epoch,np.sum((probs.argmax(axis=-1)!=data[1:])&mask))
def flat(x):return x.flatten().round(6).tolist()
json.dump(dict(kind='rnn',vocab=V,hidden=H,embedding=flat(E),recurrent=flat(R),lm_head=flat(W)),open('byte-demo.json','w'))
