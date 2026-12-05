import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class ConvertValues(BaseEstimator,TransformerMixin):
  def fit(self,X,y=None):
    return self
  def transform(self,X):
    def clean_cols(value):
      if pd.isna(value) or str(value).strip().lower() == 'exempt':
         return np.nan
      try:
       remove_map = str.maketrans("","","><%")
       clean_numbers = str(value).translate(remove_map)
       return float(clean_numbers)
      except ValueError:
         numbers_list = [ float(num) for num in clean_numbers.split("-") if num.split()]
         if len(numbers_list) >= 2:
           return np.mean(numbers_list)
         else:
           return np.nan
    X_copy = X.copy()
    for col in X_copy.columns:
      X_copy[col] = X_copy[col].apply(clean_cols)
    return X_copy.astype(np.float64)
  def get_feature_names_out(self,input_features=None):
      return input_features

class CastCategories(BaseEstimator,TransformerMixin):
  def fit(self,X,y=None):
    self.categories_ = {}
    for cols in X.columns:
      columns = X[cols].dropna().unique()
      self.categories_[cols] = columns
    return self
  def transform(self,X):
    X_copy = X.copy()
    for col in X_copy.columns:
      columns = pd.Categorical(X_copy[col],categories=self.categories_[col],ordered=False)
      X_copy[col] = columns
    return X_copy
  def get_feature_names_out(self,input_features=None):
      return input_features