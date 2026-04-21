import os
os.environ["KAGGLEHUB_CACHE"] = "D:/kagglehub"  # Windows example

import kagglehub
path = kagglehub.dataset_download("mariaherrerot/aptos2019")
print("Path to dataset files:", path)
