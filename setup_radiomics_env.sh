set -e
uv python install 3.9
uv venv --python 3.9 .venv_radiomics
uv pip install --python .venv_radiomics/Scripts/python.exe pykwalify docopt
uv pip install --python .venv_radiomics/Scripts/python.exe --only-binary :all: -r requirements_radiomics.txt
.venv_radiomics/Scripts/python.exe -c "import radiomics, SimpleITK; print('PyRadiomics', radiomics.__version__, '| SimpleITK', SimpleITK.__version__)"
