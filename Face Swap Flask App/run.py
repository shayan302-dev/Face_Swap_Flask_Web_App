from app import app

if __name__ == '__main__':
    app.run(debug=True)

# Use python run.py from the project root to start the app.
# The package name app is the folder app/, so the root file must be
# outside that package to avoid name conflicts.
# Running module files like app/views.py directly will raise
# ModuleNotFoundError for import app.