from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Movie Recommendation UI 🎬")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load files
tfidf_matrix = pickle.load(open('tfidf_matrix.pkl','rb'))
indices = pickle.load(open('indices.pkl','rb'))
df = pd.read_pickle('df.pkl')

# 🔥 Create lowercase title mapping
lowercase_indices = {title.lower(): title for title in indices.index}

def recommend(title, n=5):

    title = title.lower().strip()   # convert user input to lowercase

    if title not in lowercase_indices:
        return ["Movie not found"]

    original_title = lowercase_indices[title]  # get original title
    idx = indices[original_title]

    sim_score = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    similar_idx = sim_score.argsort()[::-1][1:n+1]

    return df['title'].iloc[similar_idx].tolist()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/recommend", response_class=HTMLResponse)
def get_recommendations(request: Request, movie_name: str = Form(...)):
    recommendations = recommend(movie_name)
    return templates.TemplateResponse("index.html", {
        "request": request,
        "recommendations": recommendations,
        "movie": movie_name
    })
