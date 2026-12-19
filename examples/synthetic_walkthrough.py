"""Fully synthetic, reproducible worked example; never presented as SEAP observations."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run(output_dir):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261217)
    ni,nx,nz=82,122,150
    il,xl,z=np.arange(ni),np.arange(nx),np.arange(nz)
    I,X=np.meshgrid(il,xl,indexing='ij')
    center=58+14*np.sin(I/12.0)+3*np.sin(I/5.0)
    dist=np.abs(X-center)
    ch=dist < 6.8
    lv=(dist>=6.8)&(dist<17.0)
    mtd=(X>65)&(X<114)&(I>27)&(I<75)
    # Area labels at target depth ~82; mtd is at depth >100 only.
    geo=np.zeros((ni,nx,nz),dtype=np.uint8)
    z3=z[None,None,:]
    channel3=ch[:,:,None] & (z3>=70)&(z3<95)
    levee3=lv[:,:,None] & (z3>=65)&(z3<95)
    mtd3=mtd[:,:,None] & (z3>=102)&(z3<128)
    geo[channel3]=1; geo[levee3]=2;geo[mtd3]=3
    # Background reflectors with geologic-driven spectral/texture changes
    phase = 2*np.pi*(z3/11.5 + 0.7*np.sin(I[:,:,None]/18.0) + 0.4*np.cos(X[:,:,None]/15.0))
    base=np.sin(phase)+0.28*np.sin(2*phase+.5)
    cube=base * (0.56+0.08*np.cos(I[:,:,None]/6))
    cube+=rng.normal(0,0.055,size=(ni,nx,nz))
    cube[channel3]+=0.5*np.sin(2*np.pi*z3/17.0)[channel3 if False else np.broadcast_to(channel3,cube.shape)] if False else 0
    # Explicit region changes
    cube=np.where(channel3,1.22*np.sin(phase+1.15)+0.28*np.sin(2*np.pi*z3/18.0),cube)
    cube=np.where(levee3,0.43*np.sin(phase+0.3)+0.10*np.sin(z3/5.0),cube)
    noise=gaussian_filter(rng.normal(0,1,size=(ni,nx,nz)),sigma=(0.4,0.4,0.9))
    cube=np.where(mtd3,0.5*noise+0.28*np.sin(z3/3.8+I[:,:,None]/4.5),cube)
    cube=gaussian_filter(cube,sigma=(0,0,0.75)).astype('float32')
    rms=np.sqrt(uniform_filter1d(cube*cube,size=13,axis=-1,mode='nearest')).astype('float32')
    meanabs=uniform_filter1d(np.abs(cube),size=11,axis=-1,mode='nearest').astype('float32')
    deriv=np.gradient(cube,2.5,axis=-1).astype('float32')
    localvar=(gaussian_filter(cube**2,sigma=(1.2,1.2,1.0))-gaussian_filter(cube,sigma=(1.2,1.2,1.0))**2).clip(0).astype('float32')
    attrs=[rms,meanabs,deriv,localvar]
    featnames=['RMS amplitude','Mean absolute amplitude','Vertical derivative','Local variance (proxy)']
    zz=82
    # A (i<41) and B (i>=41) have no overlapping voxels.
    train_domain=np.zeros((ni,nx,nz),bool); train_domain[:41]=True
    # restrict to selected stratigraphic interval to avoid irrelevant samples
    interval=np.broadcast_to((z3>=60)&(z3<132),cube.shape)
    train_idx=np.flatnonzero(train_domain & interval)
    test_domain=(~train_domain)&interval
    Xall=np.stack([a.reshape(-1) for a in attrs],axis=-1)
    scaler=StandardScaler().fit(Xall[train_idx])
    X_A=scaler.transform(Xall[train_idx])
    km=MiniBatchKMeans(n_clusters=5,random_state=2026,batch_size=4096,n_init=5).fit(X_A[::5])
    Xall_scaled=scaler.transform(Xall).astype('float32')
    labels=np.full(Xall.shape[0],-1,dtype='int16')
    ok=np.flatnonzero(interval.ravel())
    labels[ok]=km.predict(Xall_scaled[ok]).astype('int16')
    labels=labels.reshape((ni,nx,nz))
    # OOD distance to nearest fitted centroid; calibration threshold from A only
    from scipy.spatial.distance import cdist
    dA=cdist(X_A[::5],km.cluster_centers_).min(axis=1)
    threshold=float(np.quantile(dA,0.95))
    dB=cdist(Xall_scaled[test_domain.ravel()],km.cluster_centers_).min(axis=1)
    ood_frac=float((dB>threshold).mean())
    # Independent synthetic ROI correspondence; no geologic interpretation in inference
    label_flat=labels.ravel();geoflat=geo.ravel()
    tabs=np.zeros((4,5),int)
    valid=interval.ravel()
    for gt in range(4):
        for cl in range(5):
            tabs[gt,cl]=int(np.sum(valid&(geoflat==gt)&(label_flat==cl)))
    # Score illustrative; not a real SEAP validation
    ariA=adjusted_rand_score(geoflat[train_domain.ravel()&valid],label_flat[train_domain.ravel()&valid])
    ariB=adjusted_rand_score(geoflat[test_domain.ravel()],label_flat[test_domain.ravel()])
    # Explicit synthetic figure helpers
    plt.rcParams.update({'figure.dpi':135,'font.size':9,'axes.titlesize':10})
    def figsave(name):
        plt.suptitle('EXEMPLO SINTÉTICO — NÃO SÃO DADOS DO SEAP',fontsize=10,y=0.997,weight='bold')
        plt.savefig(output_dir/name,dpi=170,bbox_inches='tight')
        plt.close()
    # synthetic seismic & reference
    fig,axes=plt.subplots(1,2,figsize=(10.0,4.15))
    im=axes[0].imshow(cube[:,:,zz],origin='lower',cmap='gray',aspect='auto')
    axes[0].axhline(40.5,color='orange',ls='--',lw=1.5)
    axes[0].set_title(f'Sísmica sintética — z={zz} (índice)')
    axes[0].set_xlabel('Xline relativa');axes[0].set_ylabel('Inline relativa')
    map_geo=geo[:,:,zz].astype(float)
    im2=axes[1].imshow(map_geo,origin='lower',cmap='tab10',vmin=-0.5,vmax=4.5,aspect='auto',interpolation='nearest')
    axes[1].axhline(40.5,color='black',ls='--',lw=1.5)
    axes[1].set_title('Referência geológica independente (sintética)')
    axes[1].set_xlabel('Xline relativa')
    fig.colorbar(im2,ax=axes[1],shrink=.7,label='0=background;1=canal;2=levee;3=MTD')
    fig.tight_layout(rect=[0,0,1,.94]);figsave('S01_sintetico_sismica_e_rois.png')
    # attributes
    fig,axes=plt.subplots(2,2,figsize=(10,7.7))
    for ax,a,n in zip(axes.ravel(),attrs,featnames):
        im=ax.imshow(a[:,:,zz],origin='lower',cmap='viridis',aspect='auto')
        ax.set_title(n);ax.set_xlabel('Xline relativa');ax.set_ylabel('Inline relativa')
        fig.colorbar(im,ax=ax,shrink=.75)
    fig.tight_layout(rect=[0,0,1,.94]);figsave('S02_sintetico_atributos.png')
    # class and OOD
    fig,axes=plt.subplots(1,2,figsize=(10,4.3))
    m=np.ma.masked_less(labels[:,:,zz],0)
    im=axes[0].imshow(m,origin='lower',cmap='tab10',vmin=0,vmax=4,interpolation='nearest',aspect='auto')
    axes[0].axhline(40.5,color='black',ls='--',lw=1)
    axes[0].set_title('K-Means treinado em A e aplicado em B')
    axes[0].set_xlabel('Xline relativa');axes[0].set_ylabel('Inline relativa')
    fig.colorbar(im,ax=axes[0],shrink=.7,label='Cluster (rótulo arbitrário)')
    # OOD only in B
    distmap=np.full((ni,nx),np.nan,np.float32)
    itest=np.flatnonzero(test_domain[:,:,zz].ravel())
    scaled_slice=Xall_scaled.reshape(ni,nx,nz,-1)[:,:,zz,:].reshape(-1,4)
    distmap[41:]=cdist(scaled_slice.reshape(ni,nx,4)[41:].reshape(-1,4),km.cluster_centers_).min(axis=1).reshape(ni-41,nx)
    im=axes[1].imshow(distmap,origin='lower',cmap='magma',aspect='auto',vmin=0,vmax=max(np.nanquantile(distmap,0.99),1))
    axes[1].set_title('Distância ao centroide (somente B)')
    axes[1].set_xlabel('Xline relativa')
    fig.colorbar(im,ax=axes[1],shrink=.7)
    fig.tight_layout(rect=[0,0,1,.94]);figsave('S03_sintetico_transferencia_A_B.png')
    # contingency plot
    fig,ax=plt.subplots(figsize=(8.1,4.5))
    props=tabs/np.maximum(tabs.sum(axis=1,keepdims=True),1)
    im=ax.imshow(props,cmap='Blues',vmin=0,vmax=max(props.max(),0.3),aspect='auto')
    ax.set_xticks(np.arange(5),labels=[f'C{k+1}' for k in range(5)])
    ax.set_yticks(np.arange(4),labels=['Background','Canal','Levee','MTD'])
    ax.set_xlabel('Classes sem rótulos geológicos');ax.set_ylabel('Referência independente')
    ax.set_title('Distribuição de clusters por elemento (proporções da linha)')
    for i in range(4):
        for j in range(5):
            ax.text(j,i,f'{props[i,j]*100:.0f}%',ha='center',va='center',color='black' if props[i,j]<.4 else 'white',fontsize=8)
    fig.colorbar(im,ax=ax,label='Fração por elemento')
    fig.tight_layout(rect=[0,0,1,.93]);figsave('S04_sintetico_tabela_cruzada.png')
    # table and metadata
    df=pd.DataFrame(tabs,index=['background','channel','levee','MTD'],columns=[f'C{k+1}' for k in range(5)])
    df.to_csv(output_dir/'S04_contingencia_sintetica.csv')
    summary=pd.DataFrame([
        ['seed',20261217],['inlines A',41],['inlines B',41],
        ['n_classes',5],['depth slice index',zz],['ARIsyntheticA',round(ariA,4)],
        ['ARIsyntheticB',round(ariB,4)],['OOD_threshold_p95_A',round(threshold,4)],
        ['fraction_OOD_B',round(ood_frac,4)]],columns=['measure','value'])
    summary.to_csv(output_dir/'S05_metricas_sinteticas.csv',index=False)
    return summary
if __name__=='__main__':
    import sys
    print(run(sys.argv[1]))
