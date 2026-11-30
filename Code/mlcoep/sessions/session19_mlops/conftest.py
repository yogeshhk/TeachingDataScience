# pytest collects test_api.py, which loads mpg_model.joblib at import. The lab builds that file by running
# train_model.py first; under pytest this file does the same, once, if the model is missing.
import os
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(HERE, "mpg_model.joblib")):
    runpy.run_path(os.path.join(HERE, "train_model.py"))
