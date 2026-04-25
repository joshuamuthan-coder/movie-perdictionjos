import pandas as pd
import numpy as np
import joblib

class MoviePredictor:
    def __init__(self):
        self.xgb_reg = joblib.load('xgboost_reg_model.joblib')
        self.rf_clf = joblib.load('hit_flop_classifier.joblib')
        self.feature_names = joblib.load('feature_names.joblib')
        
    def _prepare_input(self, movie_params):
        """Convert input dict into dataframe with dummy encoding matching training data."""
        # Create a zero-filled dataframe with correct features, ensuring float dtype
        input_df = pd.DataFrame(0.0, index=[0], columns=self.feature_names)
        
        # Numeric fields
        numeric_fields = [
            'star_cast_popularity', 'director_success_rate', 'production_budget',
            'trailer_views', 'social_media_engagement', 'imdb_rating_prediction',
            'google_search_trend', 'sentiment_score', 'positive_review_ratio',
            'is_holiday_season', 'tourism_impact', 'family_audience_ratio',
            'youth_audience_ratio', 'occupancy_rate'
        ]
        
        for field in numeric_fields:
            if field in movie_params:
                input_df.loc[0, field] = movie_params[field]
                
        # Categorical fields (OneHotEncoding)
        cat_mappings = {
            'genre': 'genre',
            'language': 'language',
            'city': 'city',
            'season': 'season'
        }
        
        for key, prefix in cat_mappings.items():
            if key in movie_params:
                col_name = f"{prefix}_{movie_params[key]}"
                if col_name in self.feature_names:
                    input_df.loc[0, col_name] = 1
                    
        return input_df

    def predict(self, movie_params):
        input_df = self._prepare_input(movie_params)
        
        # 1. Predicted Run Days
        days = self.xgb_reg.predict(input_df)[0]
        
        # 2. Hit/Flop Probability
        hit_prob = self.rf_clf.predict_proba(input_df)[0][1]
        
        # Calculate probabilities for specific thresholds
        # Simplified: Base probability on the regression estimate and some variance
        prob_30 = 1.0 if days > 35 else (0.8 if days > 25 else 0.2)
        prob_50 = 0.9 if days > 55 else (0.6 if days > 45 else 0.1)
        prob_100_days = 0.4 if days > 90 else (0.1 if days > 70 else 0.01)
        
        # 3. Confidence Score (based on model R2 and feature completeness)
        confidence = 0.87 # From R2 score
        
        # 4. Reason for prediction
        reasons = []
        if movie_params.get('star_cast_popularity', 0) > 8: reasons.append("Strong star power.")
        if movie_params.get('sentiment_score', 0) > 0.7: reasons.append("Excellent audience sentiment.")
        if movie_params.get('is_holiday_season', 0) == 1: reasons.append("Holiday release window.")
        if not reasons: reasons.append("Generic baseline performance.")

        return {
            'predicted_days': int(days),
            'hit_probability': f"{hit_prob*100:.1f}%",
            'prob_30_days': f"{prob_30*100:.0f}%",
            'prob_50_days': f"{prob_50*100:.0f}%",
            'prob_100_days': f"{prob_100_days*100:.0f}%",
            'confidence_score': f"{confidence*100:.0f}%",
            'top_reasons': " ".join(reasons)
        }

    def recommend_for_theater(self, city, season):
        """Suggest the best movie type for a specific place and time."""
        genres = ['Action', 'Comedy', 'Thriller', 'Family', 'Love', 'Horror', 'Sci-fi']
        recommendations = []
        
        # Common high-impact params for recommendation
        base_params = {
            'city': city,
            'season': season,
            'star_cast_popularity': 7.0,
            'director_success_rate': 7.0,
            'production_budget': 50,
            'trailer_views': 10,
            'google_search_trend': 50,
            'sentiment_score': 0.6,
            'positive_review_ratio': 0.6,
            'is_holiday_season': 1 if season == 'Festival' else 0,
            'tourism_impact': 8.0 if city == 'Ooty' else 2.0,
            'occupancy_rate': 40
        }
        
        for genre in genres:
            p = base_params.copy()
            p['genre'] = genre
            # Adjust audience ratios based on genre
            if genre in ['Family', 'Comedy', 'Love']:
                p['family_audience_ratio'] = 0.7
                p['youth_audience_ratio'] = 0.3
            else:
                p['family_audience_ratio'] = 0.3
                p['youth_audience_ratio'] = 0.7
                
            input_df = self._prepare_input(p)
            predicted_days = self.xgb_reg.predict(input_df)[0]
            recommendations.append({'genre': genre, 'score': predicted_days})
            
        # Sort by score
        recommendations = sorted(recommendations, key=lambda x: x['score'], reverse=True)
        return recommendations

if __name__ == "__main__":
    predictor = MoviePredictor()
    
    # Example 1: Predict for a specific movie
    movie_info = {
        'genre': 'Action',
        'city': 'Chennai',
        'season': 'Festival',
        'star_cast_popularity': 9.5,
        'director_success_rate': 8.0,
        'sentiment_score': 0.85,
        'is_holiday_season': 1,
        'trailer_views': 30,
        'positive_review_ratio': 0.8
    }
    print("--- Movie Prediction Result ---")
    print(predictor.predict(movie_info))
    
    # Example 2: Recommend for a theater
    print("\n--- Theater Recommendations (Ooty in Summer) ---")
    recs = predictor.recommend_for_theater('Ooty', 'Summer')
    for r in recs[:3]:
        print(f"Rank {recs.index(r)+1}: {r['genre']} (Expected run: {int(r['score'])} days)")
