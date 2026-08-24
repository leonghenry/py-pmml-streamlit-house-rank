# House Rank Streamlit App

This Streamlit app uses a PMML logistic regression model to classify a house as `High` or `Low` rank.

## Run locally

```powershell
conda activate knime_py2
python -m pip install -r requirements.txt
conda install -c conda-forge openjdk -y
python -m streamlit run py_pmml_streamlit_hse_ranking.py
```

Open `http://localhost:8501` in a browser.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Create a new app at https://share.streamlit.io/.
3. Select this repository and its branch.
4. Set the main file to `py_pmml_streamlit_hse_ranking.py`.

`requirements.txt` installs the Python dependencies, while `packages.txt` installs the JDK required by `pypmml`.