import pandas as pd
import numpy as np
import os

# Set seed for reproducibility
np.random.seed(42)

def generate_movie_data(n_samples=2000):
    genres = ['Action', 'Comedy', 'Thriller', 'Family', 'Love', 'Horror', 'Sci-fi']
    languages = ['Tamil', 'English', 'Hindi', 'Telugu']
    cities = ['Chennai', 'Coimbatore', 'Salem', 'Ooty']
    seasons = ['Summer', 'Winter', 'Festival', 'Monsoon']

    data = []

    for i in range(n_samples):
        genre = np.random.choice(genres)
        language = np.random.choice(languages)
        city = np.random.choice(cities)
        season = np.random.choice(seasons)
        
        star_pop = np.random.uniform(2, 10)
        director_success = np.random.uniform(2, 10)
        budget = np.random.uniform(5, 200) # Crores
        trailer_views = np.random.uniform(1, 50) # Millions
        social_engagement = np.random.uniform(1, 10)
        imdb_pred = np.random.uniform(4, 9)
        
        google_trend = np.random.uniform(10, 100)
        sentiment_score = np.random.uniform(0.3, 0.9)
        pos_review_ratio = np.random.uniform(0.2, 0.9)
        
        holiday = 1 if season == 'Festival' or (season == 'Summer' and np.random.rand() > 0.5) else 0
        tourism_impact = np.random.uniform(1, 10) if city == 'Ooty' else np.random.uniform(1, 3)
        family_ratio = np.random.uniform(0.4, 0.8) if genre in ['Family', 'Comedy', 'Love'] else np.random.uniform(0.1, 0.4)
        youth_ratio = 1 - family_ratio
        
        # Logic for Run Days calculation
        base_days = 7
        run_days = base_days + (1.5 * star_pop) + (1.2 * director_success) + (2.5 * np.log1p(trailer_views))
        run_days += (10 * sentiment_score) + (8 * holiday) + (5 * pos_review_ratio)
        
        # Genre-City interactions
        if city == 'Chennai' and genre in ['Action', 'Thriller']:
            run_days += 10
        elif city == 'Ooty' and genre in ['Love', 'Horror']:
            run_days += 12
        elif city == 'Coimbatore' and genre == 'Family':
            run_days += 8
        elif city == 'Salem' and genre == 'Action':
            run_days += 7
            
        # Sentiment impact
        if sentiment_score > 0.7:
            run_days *= 1.3
        elif sentiment_score < 0.4:
            run_days *= 0.7
            
        # Add noise
        run_days += np.random.normal(0, 3)
        run_days = max(1, int(run_days)) # Min 1 day
        
        # Occupancy Rate (approximate correlative with run days)
        occupancy = min(95, max(10, run_days * 0.8 + np.random.normal(0, 10)))
        
        # Random date between 2020 and 2026
        start_date = pd.to_datetime('2020-01-01')
        end_date = pd.to_datetime('2026-12-31')
        random_days = np.random.randint(0, (end_date - start_date).days)
        release_date = start_date + pd.Timedelta(days=random_days)
        
        data.append({
            'movie_name': f"Movie_{i}",
            'release_date': release_date.strftime('%Y-%m-%d'),
            'genre': genre,
            'language': language,
            'city': city,
            'season': season,
            'star_cast_popularity': round(star_pop, 2),
            'director_success_rate': round(director_success, 2),
            'production_budget': round(budget, 2),
            'trailer_views': round(trailer_views, 2),
            'social_media_engagement': round(social_engagement, 2),
            'imdb_rating_prediction': round(imdb_pred, 2),
            'google_search_trend': round(google_trend, 2),
            'sentiment_score': round(sentiment_score, 2),
            'positive_review_ratio': round(pos_review_ratio, 2),
            'is_holiday_season': holiday,
            'tourism_impact': round(tourism_impact, 2),
            'family_audience_ratio': round(family_ratio, 2),
            'youth_audience_ratio': round(youth_ratio, 2),
            'occupancy_rate': round(occupancy, 2),
            'run_days': run_days
        })

    df = pd.DataFrame(data)
    df.to_csv('movie_data.csv', index=False)
    print(f"Dataset generated with {n_samples} samples and saved to 'movie_data.csv'")

if __name__ == "__main__":
    generate_movie_data()
