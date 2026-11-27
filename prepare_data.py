import seaborn as sns
df = sns.load_dataset("diamonds")
df.to_csv("data/diamonds.csv", index=False)
print("Hazirdir:", df.shape)