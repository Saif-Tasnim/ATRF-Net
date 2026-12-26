"""Fast local tests. Does not train the neural architecture or generate paper results."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import atrf_net as a

class EvaluationTests(unittest.TestCase):
    def test_preprocessing_and_counts(self):
        a.smoke_test()

    def test_taxonomies(self):
        self.assertEqual(a.cic_family('Web Attack � XSS'),'web attack')
        self.assertEqual(a.cic_family('Heartbleed'),'exploitation infiltration')
        self.assertEqual(a.iot_family('MITM-ArpSpoofing'),'spoofing')
        self.assertEqual(a.iot_family('DictionaryBruteForce'),'brute force')
        self.assertEqual(a.iot_family('BenignTraffic'),'Benign')
        with self.assertRaises(ValueError): a.iot_family('not an official label')

    def test_dataset_reserve_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pd.DataFrame({'Flow Duration':np.arange(100,dtype=float),
                            'Label':['BENIGN']*90+['Heartbleed']*10})
            d.to_csv(Path(tmp)/'Monday.csv',index=False)
            out,audit=a.read_dataset(tmp,'cicids2017',20,42)
            self.assertEqual(audit['source_rows'],100)
            self.assertEqual(len(out[out['__label']=='exploitation infiltration']),10)
            Dup=pd.concat([out,out.iloc[[0]]],ignore_index=True)
            res,info=a.deduplicate(Dup)
            self.assertEqual(len(res),len(out))

    def test_oof_excludes_holdout(self):
        class IdentityPrep:
            def transform(self,X): return X.to_numpy()
        class FakePair:
            def __init__(self,cfg,seed,k,**opts): self.k=k; self.prep=IdentityPrep()
            def fit(self,X,y,V,z):
                self.training_ids=set(X.iloc[:,0])|set(V.iloc[:,0])
                return self
            def features(self,A):
                if self.training_ids.intersection(A[:,0]): raise AssertionError('OOF contaminated')
                p=np.full((len(A),self.k),1/self.k)
                return np.concatenate([p,p],axis=1)
        X=pd.DataFrame({'row':np.arange(90),'feat':np.random.default_rng(123).normal(size=90)})
        y=np.tile(np.arange(3),30); V=pd.DataFrame({'row':np.arange(100,115),'feat':0.})
        z=np.tile(np.arange(3),5)
        cfg=a.Config(folds=3,meta_trees=5,jobs=1)
        with patch.object(a,'Pair',FakePair):
            estimator=a.ATRF(cfg,42,3).fit(X,y,V,z)
        self.assertEqual(estimator.oof.shape,(90,6))
        self.assertEqual(set(estimator.fold_ids),{0,1,2})
        self.assertTrue(np.isfinite(estimator.oof).all())

    def test_reporting(self):
        y=np.array([0,0,1,1,2,2])
        p=np.eye(3)[[0,1,1,1,2,0]]*.8+.2/3
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            a.plots_and_audit(y,p,['A','B','C'],path)
            cm=pd.read_csv(path/'ATRF_confusion_matrix.csv',index_col=0)
            self.assertEqual(cm.values.sum(),6)
            self.assertTrue((cm.sum(1)==2).all())
            rows=[dict(dataset='synthetic',seed=i,model='test',**a.metrics(y,p,3)) for i in [42,123,2026]]
            a.summary_table(rows,path,['dataset','model'])
            self.assertTrue((path/'paper_table_mean_sd.csv').is_file())
            self.assertTrue((path/'ATRF_PR.png').is_file())
            self.assertTrue((path/'ATRF_ROC.png').is_file())

if __name__=='__main__': unittest.main()
