import os
import pandas as pd
from predictor import MoviePredictor

def get_manual_input():
    print("\n--- Manual Movie Entry ---")
    genre = input("Enter Genre (Action, Comedy, Thriller, Family, Love, Horror, Sci-fi): ").capitalize()
    city = input("Enter City (Chennai, Coimbatore, Salem, Ooty): ").capitalize()
    season = input("Enter Season (Summer, Winter, Festival, Monsoon): ").capitalize()
    
    try:
        star_pop = float(input("Star Cast Popularity (1-10): "))
        director_success = float(input("Director Success Rate (1-10): "))
        budget = float(input("Production Budget (in Crores): "))
        trailer_views = float(input("Trailer Views (in Millions): "))
        sentiment_score = float(input("Sentiment Score (0-1): "))
        is_holiday = int(input("Is it a holiday season? (1 for Yes, 0 for No): "))
    except ValueError:
        print("Invalid input. Using default moderate values.")
        star_pop, director_success, budget, trailer_views, sentiment_score, is_holiday = 5, 5, 50, 10, 0.5, 0

    return {
        'genre': genre,
        'city': city,
        'season': season,
        'star_cast_popularity': star_pop,
        'director_success_rate': director_success,
        'production_budget': budget,
        'trailer_views': trailer_views,
        'sentiment_score': sentiment_score,
        'is_holiday_season': is_holiday,
        'occupancy_rate': 40 # Default assumption for manual prediction
    }

def run_interactive_system():
    # Initialize Predictor (loads models)
    if not os.path.exists('xgboost_reg_model.joblib'):
        print("\n[INFO] Models not found. Training on default synthetic data first...")
        from movie_data_generator import generate_movie_data
        from eda_preprocessing import perform_eda_and_preprocessing
        from model_training import train_models
        generate_movie_data(500)
        perform_eda_and_preprocessing()
        train_models()
        
    predictor = MoviePredictor()

    while True:
        print("\n====================================================")
        print("MOVIE THEATER RUN PREDICTION SYSTEM - INTERACTIVE")
        print("====================================================")
        print("1. Predict for a specific movie (Manual Entry)")
        print("2. Get Recommendations for a Theater (Time/Place)")
        print("3. Analyze a Dataset (Provide CSV path)")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1/2/3/4): ")
        
        if choice == '1':
            movie_info = get_manual_input()
            res = predictor.predict(movie_info)
            print("\n" + "="*40)
            print("PREDICTION RESULTS")
            print("="*40)
            print(f"Predicted Run: {res['predicted_days']} days")
            print(f"Hit Probability: {res['hit_probability']}")
            print(f"50-Day Probability: {res['prob_50_days']}")
            print(f"Key Drivers: {res['top_reasons']}")

        elif choice == '2':
            city = input("Enter City (Chennai, Coimbatore, Salem, Ooty): ").capitalize()
            season = input("Enter Season (Summer, Winter, Festival, Monsoon): ").capitalize()
            print(f"\n--- Recommendations for {city} during {season} ---")
            recs = predictor.recommend_for_theater(city, season)
            for i, r in enumerate(recs[:3]):
                print(f"Rank {i+1}: {r['genre']} (Expected run: {int(r['score'])} days)")

        elif choice == '3':
            path = input("Enter the path to your CSV file: ")
            if os.path.exists(path):
                print(f"Loading {path} for analysis...")
                df = pd.read_csv(path)
                print(f"Successfully loaded {len(df)} rows.")
                print(df.head())
            else:
                print("File not found.")
        
        elif choice == '4':
            print("Exiting. Thank you for using the Prediction System!")
            break
        else:
            print("Invalid choice. Please try again.")

    print("\n====================================================")

if __name__ == "__main__":
    run_interactive_system()
