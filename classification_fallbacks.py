"""Lightweight fallback backends used by SeisFacies when optional ML packages are absent."""
from __future__ import annotations
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.cluster import MiniBatchKMeans

class NumpyMiniSom:
    """Small MiniSom-compatible subset: constructor, train_random, get_weights.
    Used only when the minisom package is unavailable.
    """
    def __init__(self,x,y,input_len,sigma=1.0,learning_rate=0.5,neighborhood_function='gaussian',random_seed=0):
        self.x=int(x); self.y=int(y); self.input_len=int(input_len)
        self.sigma=float(sigma); self.lr=float(learning_rate)
        self.rng=np.random.default_rng(random_seed)
        W=self.rng.normal(size=(self.x,self.y,self.input_len)).astype(np.float32)
        W/=np.linalg.norm(W,axis=2,keepdims=True)+1e-8
        self._W=W
        gx,gy=np.meshgrid(np.arange(self.x),np.arange(self.y),indexing='ij')
        self._coords=np.stack([gx,gy],axis=-1)
    def train_random(self,X,num_iteration=2000):
        X=np.asarray(X,dtype=np.float32)
        if len(X)==0: return
        # initialize prototypes from data
        idx=self.rng.choice(len(X),size=self.x*self.y,replace=len(X)<self.x*self.y)
        self._W=X[idx].reshape(self.x,self.y,self.input_len).copy()
        n=int(num_iteration)
        for it in range(n):
            z=X[self.rng.integers(0,len(X))]
            d=((self._W-z)**2).sum(axis=2)
            b=np.unravel_index(np.argmin(d),d.shape)
            frac=1.0-it/max(n,1)
            lr=max(0.02,self.lr*frac)
            sig=max(0.35,self.sigma*frac)
            dd=((self._coords[...,0]-b[0])**2+(self._coords[...,1]-b[1])**2)
            h=np.exp(-dd/(2*sig*sig)).astype(np.float32)
            self._W += lr*h[...,None]*(z-self._W)
    def get_weights(self):
        return self._W

class SklearnAEKMeans:
    """Autoencoder + KMeans fallback based on sklearn MLPRegressor.
    The bottleneck is the 3rd hidden layer and uses ReLU activation.
    """
    def __init__(self,n_clusters,latent_dim=None,random_state=0,max_train=50000,max_iter=35):
        self.n_clusters=int(n_clusters); self.latent_dim=latent_dim; self.random_state=random_state
        self.max_train=int(max_train); self.max_iter=int(max_iter)
        self.ae=None; self.km=None
    @staticmethod
    def _relu(z): return np.maximum(z,0.0)
    def encode(self,X):
        Z=np.asarray(X,dtype=np.float32)
        if self.ae is None: raise RuntimeError('Model not fitted')
        # First 3 hidden layers: 64 -> 32 -> bottleneck
        for i in range(3):
            Z=Z@self.ae.coefs_[i]+self.ae.intercepts_[i]
            Z=self._relu(Z)
        return Z.astype(np.float32)
    def fit(self,X):
        X=np.asarray(X,dtype=np.float32)
        rng=np.random.default_rng(self.random_state)
        if len(X)>self.max_train:
            Xfit=X[rng.choice(len(X),self.max_train,replace=False)]
        else: Xfit=X
        D=X.shape[1]; Dlat=int(self.latent_dim or min(16,max(2,D)))
        self.ae=MLPRegressor(
            hidden_layer_sizes=(64,32,Dlat,32,64),activation='relu',solver='adam',
            batch_size=min(512,max(32,len(Xfit)//20)),learning_rate_init=1e-3,
            max_iter=self.max_iter,early_stopping=True,validation_fraction=0.1,
            n_iter_no_change=5,random_state=self.random_state,verbose=False
        )
        self.ae.fit(Xfit,Xfit)
        Z=self.encode(Xfit)
        self.km=MiniBatchKMeans(n_clusters=self.n_clusters,random_state=self.random_state,batch_size=4096,n_init=5)
        self.km.fit(Z)
        return self
    def predict(self,X):
        return self.km.predict(self.encode(X))
