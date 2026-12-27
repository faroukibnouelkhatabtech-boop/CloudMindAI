import time
import unittest
import numpy as np

from cloudmind.live import HostCollector, LiveAutoencoder, Monitor, METRICS
from cloudmind.api import create_app
from fastapi.testclient import TestClient


class LiveModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.baseline = np.tile([8, 45, .2, .1], (90, 1)) + rng.normal(0, [1., .08,.03,.02], (90,4))
        self.baseline = np.maximum(self.baseline, 0).astype(np.float32)

    def test_host_collector(self):
        c=HostCollector()
        time.sleep(.05)
        values=c()
        self.assertEqual(values.shape,(4,))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values>=0).all())
        self.assertLessEqual(values[0],100)
        self.assertLessEqual(values[1],100)

    def test_live_model_and_explanation(self):
        m=LiveAutoencoder().fit(self.baseline)
        anomaly=self.baseline[-5:].copy()
        anomaly[:,0]=95
        r=m.score(anomaly)
        self.assertTrue(r["anomaly"])
        self.assertEqual(r["top_metric"],"cpu")
        self.assertAlmostEqual(sum(r["contributions"].values()),100,places=6)
        self.assertEqual(set(r["contributions"]),set(METRICS))
        self.assertTrue(np.isfinite(r["score"]))

    def test_monitor_flow(self):
        m=Monitor(baseline_size=90,allow_load=False)
        for row in self.baseline:
            m.ingest(row)
        self.assertEqual(m.snapshot()["state"],"ready")
        normal=self.baseline[-1].copy()
        for _ in range(5): m.ingest(normal)
        high=normal.copy();high[0]=96
        for _ in range(5): m.ingest(high)
        s=m.snapshot()
        self.assertTrue(s["latest"]["anomaly"])
        self.assertGreater(len(s["alerts"]),0)
        self.assertEqual(s["latest"]["top_metric"],"cpu")
        m.recalibrate()
        self.assertEqual(m.snapshot()["state"],"calibration")
        self.assertFalse(m.snapshot()["history"])

    def test_api(self):
        monitor=Monitor(collector=lambda:np.array([7,45,.2,.1]),interval=.03,baseline_size=20,allow_load=False)
        with TestClient(create_app(monitor)) as c:
            self.assertEqual(c.get("/health").json()["status"],"ok")
            self.assertEqual(c.get("/v1/snapshot?limit=0").status_code,422)
            self.assertEqual(c.post("/v1/demo/load").status_code,403)
            self.assertEqual(c.post("/v1/demo/load",headers={"X-CloudMind-Action":"local"}).status_code,409)
            for _ in range(1500):
                s=c.get("/v1/snapshot").json()
                if s["state"]=="ready": break
                time.sleep(.02)
            self.assertEqual(s["state"],"ready")
            self.assertEqual(c.post("/v1/recalibrate",headers={"X-CloudMind-Action":"local"}).json()["status"],"calibration")
            self.assertEqual(c.get("/v1/alerts").status_code,200)


if __name__=="__main__":
    unittest.main()
