import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_squared_error

MODEL_FILE="model.pkl"
PIPELINE_FILE="pipeline.pkl"

def build_pipeline(num_attrbs, cat_attrbs):


    num_pipeline=Pipeline([
        ("Scaler",StandardScaler())
    ])

    cat_pipeline=Pipeline([
        ("OneHotEncoding", OneHotEncoder())
    ])

    full_pipeline=ColumnTransformer([
        ("Numerical",num_pipeline,num_attrbs),
        ("Categorical",cat_pipeline,cat_attrbs)
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):

    salary=pd.read_csv("global_ai_jobs.csv")

    split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(salary,salary["experience_level"]):
        
        salary.loc[test_index].to_csv("input.csv",index=False)
        salary=salary.loc[train_index]
    
    salary_features = salary.drop(columns=["salary_usd","id"],axis=1)
    salary_labels=salary["salary_usd"].copy()

    num_attributes=salary_features.select_dtypes(include=["float64","int64"]).columns.tolist()
    cat_attributes=salary_features.select_dtypes(include="object").columns.tolist()

    pipeline=build_pipeline(num_attributes,cat_attributes)
    salary_final= pipeline.fit_transform(salary_features)

    model=RandomForestRegressor(random_state=42)
    model.fit(salary_final,salary_labels)

    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    print("Congrats!! Your Model Has Been Trained Successfully")

else:
    model=joblib.load(MODEL_FILE)
    pipeline=joblib.load(PIPELINE_FILE)

    input_data=pd.read_csv("input.csv")
    transformed_input=pipeline.transform(input_data)
    predictions=model.predict(transformed_input)
    input_data["salary_usd"]=predictions

    input_data.to_csv("output.csv",index=False)
    print("Interference Completed!! Results saved to 'output.csv' ")