# TCDMushrooms
ST3005 INFORMATION SYSTEMS Group Project Repo

## General information

Selected topic : Will this mushroom kill you ? 

Expected output : Yes/No 

Unwanted output : Maybe 

## Structure of the repo 

For ease of maintenance, it would be nice to separate different aspects of the project. 

With this in mind, the main directories would be : 

- data/ : data sets used, format to be determined.
- presentation/ : slides and everything else used for the presentation
- report_data/ : generated elements by the code
- src/ : code used in the project 

## Dataset sources  
- https://archive.ics.uci.edu/dataset/848/secondary+mushroom+dataset

## How to run

We follow the same principle as the practicals in class, using a virtual environment. 

The required packages are : 
- numpy
- matplotlib
- seaborn
- scipy
- pandas 

You can either set up the venv yourself, or use the script for your system
- linux : ``` bash setup.sh ```
- windows : ``` .\setup.bat ``` 

Note : If you do not have the data and / or the graphs directory, create it 
