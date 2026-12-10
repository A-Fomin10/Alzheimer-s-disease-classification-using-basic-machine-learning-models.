SUMMARY
Hello, in this README, I will talk about the project and how to reproduce it.
This Project was made for the Introduction to Machine Learning class in the Fall-2026 semester.
In this work, several basic Machine Learning models were used, such as:
Logistic Regression, SVMs, KNN, Random Forest, Decision Tree.
They were used on the OASIS-1 Dataset for binary and multiclass classification tasks. Our goal was to
effectively predict the prevalence of Alzheimer's disease and its severity across patients.

PROJECT REPRODUCTION
To reproduce this work, you first need to request access and install the OASIS-1 Dataset using this link:
https://sites.wustl.edu/oasisbrains/home/oasis-1/
Follow the OASIS-1 installation instructions. 
For our project, our main code file 'oasis_classification_project.py' was in the same folder as all the
unzipped OASIS-1 files.
After that, you can open the code file and run it.

REQUIRED PACKAGES
Python version
==============
Python==3.13.1

Direct packages used by oasis_classification project.py
=====================================================
numpy>=2.2.5
pandas>=2.2.3
scipy>=1.18.1
scikit-learn>=1.9.1
matplotlib>=3.10.1
openpyxl>=3.1.5

Pip install command to download all the packages required in one command.
============================
python -m pip install numpy==2.2.5 pandas==2.2.3 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.10.1 openpyxl==3.1.5

Optional package
================
xlrd
Install xlrd==2.0.1 if the script will need to read legacy .xls files.
The checked environment does not currently have xlrd installed.
The supplied OASIS .xlsx spreadsheets use openpyxl and do not require xlrd.

=====
- The package versions above were obtained from the installed Python environment.
- argparse, re, struct, tarfile, warnings, zipfile, and pathlib are Python standard-library modules.
- joblib==1.6.0 and threadpoolctl==3.7.0 are installed scikit-learn dependencies but are not direct imports in the script.
