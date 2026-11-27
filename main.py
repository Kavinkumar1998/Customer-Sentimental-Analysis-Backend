from src.data.load_data import load_data
from src.data.preprocess import create_sentiment
from src.data.preprocess import clean_text
from src.data.process_dataset import process_dataset
import pandas as pd
from joblib import Parallel, delayed

# df = load_data("data/raw/Reviews.csv")

 
# print(df.head())
# print(df.columns)

 
 
# df["sentiment"] =  Parallel(n_jobs=-1, batch_size=2000)(
#     delayed(create_sentiment)(text) for text in df["Text"]
# )

 
# print(
#     df[["Text","sentiment"]].head()
# )

if __name__ == "__main__":
  process_dataset()

  