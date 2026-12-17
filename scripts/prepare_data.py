"""Build the small, clean corpora we embed. No ML here: pandas filtering only."""
import pandas as pd, re
k = pd.read_parquet("data/raw/Kisan_Call_Centre_Transcripts/data/train-00000-of-00001.parquet")
k = k.dropna(subset=["QueryText", "KccAns"])
k = k[~k.QueryType.fillna("").str.contains("weather", case=False)]
k = k[~k.QueryText.str.contains("weather", case=False)]
k["q"] = k.QueryText.str.strip(); k["a"] = k.KccAns.str.strip()
k = k[(k.q.str.len() > 15) & (k.a.str.len() > 15)]
k = k.drop_duplicates(subset=["q"])
k = k.sort_values("year", ascending=False)
# balanced across states, capped total
k = k.groupby("StateName").head(1500)
k = k.sample(n=min(len(k), 20000), random_state=7)
cols = ["StateName","DistrictName","Crop","QueryType","q","a","year"]
k[cols].reset_index(drop=True).to_parquet("data/kcc_subset.parquet")
print("kcc", len(k), k.StateName.nunique(), "states")
s = pd.read_csv("data/raw/GovtScheme_AI/myscheme_cleaned.csv")
agri = s.Category.fillna("").str.contains("Agricultur", case=False) | s.combined_text.fillna("").str.contains(r"farmer|kisan|agricultur|crop", case=False)
s = s[agri].reset_index(drop=True)
s.to_parquet("data/schemes_agri.parquet"); print("schemes", len(s))
