"""Downloads the public Twitter dataset (Davidson et al., 2017)."""
import os
import urllib.request

URL = ("https://raw.githubusercontent.com/t-davidson/"
       "hate-speech-and-offensive-language/master/data/labeled_data.csv")

os.makedirs("data", exist_ok=True)
urllib.request.urlretrieve(URL, "data/tweets.csv")
print("Saved data/tweets.csv")
