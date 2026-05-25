import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import(
accuracy_score,
confusion_matrix,
classification_report
)

st.set_page_config(
page_title="SVM Classification",
page_icon="❤️",
layout="wide"
)

# CSS

st.markdown("""

<style>

[data-testid="stSidebar"]{
background-color:#222831;
}

[data-testid="stSidebar"] *{
color:white;
}

.main-title{

background:linear-gradient(
90deg,
#4A00E0,
#8E2DE2
);

padding:25px;
border-radius:15px;
text-align:center;
color:white;
margin-bottom:25px;

}

.prediction-box{

background:#f0f2f6;
padding:20px;
border-radius:15px;
text-align:center;
font-size:28px;
font-weight:bold;

}

</style>

""",
unsafe_allow_html=True)

st.markdown("""

<div class='main-title'>

<h1>❤️ SVM Classification</h1>

<h3>Heart Disease Prediction System</h3>

</div>

""",
unsafe_allow_html=True)

model=pickle.load(
open(
"model.pkl",
"rb"
)
)

scaler=pickle.load(
open(
"scaler.pkl",
"rb"
)
)

df=pd.read_csv(
"heart.csv"
)

page=st.sidebar.radio(
"",
[
"🏠 Dashboard",
"📊 EDA",
"📈 Model Evaluation",
"🔍 Prediction"
]
)

# Dashboard

if page=="🏠 Dashboard":

    c1,c2,c3,c4=st.columns(4)

    c1.metric(
    "Rows",
    df.shape[0]
    )

    c2.metric(
    "Columns",
    df.shape[1]
    )

    c3.metric(
    "Features",
    len(df.columns)-1
    )

    c4.metric(
    "Classes",
    "2"
    )

    st.dataframe(
    df.head()
    )

# EDA

elif page=="📊 EDA":

    tab1,tab2=st.tabs(
    [
    "Distribution",
    "Correlation"
    ]
    )

    with tab1:

        feature=st.selectbox(
        "Select Feature",
        df.columns[:-1]
        )

        fig,ax=plt.subplots()

        ax.hist(
        df[feature],
        bins=30
        )

        st.pyplot(
        fig
        )

    with tab2:

        corr=df.corr()

        fig,ax=plt.subplots(
        figsize=(10,8)
        )

        c=ax.imshow(
        corr
        )

        plt.colorbar(c)

        plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
        )

        plt.yticks(
        range(len(corr.columns)),
        corr.columns
        )

        st.pyplot(
        fig
        )

# Evaluation

elif page=="📈 Model Evaluation":

    X=df.drop(
    "target",
    axis=1
    )

    y=df["target"]

    X_train,X_test,y_train,y_test=(

    train_test_split(
    X,
    y,
    test_size=.2,
    random_state=42
    )

    )

    X_test=scaler.transform(
    X_test
    )

    pred=model.predict(
    X_test
    )

    accuracy=accuracy_score(
    y_test,
    pred
    )

    cm=confusion_matrix(
    y_test,
    pred
    )

    c1,c2,c3=st.columns(3)

    c1.metric(
    "Accuracy",
    f"{accuracy:.3f}"
    )

    c2.metric(
    "Correct",
    np.sum(
    pred==y_test
    )
    )

    c3.metric(
    "Wrong",
    np.sum(
    pred!=y_test
    )
    )

    st.subheader(
    "Classification Report"
    )

    report=classification_report(
    y_test,
    pred,
    output_dict=True
    )

    st.dataframe(
    pd.DataFrame(
    report
    ).transpose()
    )

# Prediction

elif page=="🔍 Prediction":

    values=[]

    cols=st.columns(2)

    for i,feature in enumerate(
    df.columns[:-1]
    ):

        with cols[i%2]:

            value=st.number_input(
            feature,
            value=float(
            df[feature].mean()
            )
            )

            values.append(
            value
            )

    if st.button(
    "Predict"
    ):

        arr=np.array(
        values
        ).reshape(1,-1)

        arr=scaler.transform(
        arr
        )

        pred=model.predict(
        arr
        )

        if pred[0]==1:

            result="Heart Disease Detected ❤️"

            st.error(
            result
            )

        else:

            result="No Heart Disease ✅"

            st.success(
            result
            )

            st.balloons()