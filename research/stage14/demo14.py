"""One new device. The learner only gets histories and an index-to-reading callback."""
from cwm14 import learn
from exam14 import make
import numpy as np

if __name__ == "__main__":
    # Pick an instrument outside the learner. Only the callback below can measure it.
    name, sensor, _ = make(0)[1]
    rng = np.random.default_rng([14261220, 0, 1, 0])
    x = rng.uniform(-1., 1., (464, 8, 3))
    noise = rng.normal(0., .35*np.sqrt(2), 208)
    calls = []

    def observe(i):
        if not 0 <= i < 208 or i in calls:
            raise ValueError(i)
        calls.append(i)
        return sensor(x[i:i+1])[0] + noise[i]

    forecast, diary = learn(x[:192], x[192:208], observe)
    assert len(calls) == 64 and calls == diary["requested"]
    mae = np.mean(np.abs(forecast(x[208:])-sensor(x[208:])))
    print(name, len(calls), diary["cwm"]["deployed"], "MAE", mae)
    print(diary["cwm"]["program"])
    np.testing.assert_allclose(mae, .5005178245453104, atol=1.e-8)
