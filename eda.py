import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv(
"heart.csv"
)

print(
df.info()
)

print(
df.describe()
)

df.hist(
figsize=(15,10)
)

plt.show()

corr=df.corr()

plt.figure(
figsize=(10,8)
)

plt.imshow(
corr
)

plt.colorbar()

plt.xticks(
range(len(corr.columns)),
corr.columns,
rotation=90
)

plt.yticks(
range(len(corr.columns)),
corr.columns
)

plt.show()