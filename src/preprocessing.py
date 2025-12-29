import pandas as pd
import os 

class HabitPreprocessing:
    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.features_drop = [
            "day_of_week",
            "habit_done_today",
            "days_since_last_skip",
            "sleep_quality",
            "is_weekend"
        ]

    def load(self):
        self.df = pd.read_csv(self.input_path)
        return self.df
        
    def clean_features(self):
        self.df = self.df.drop(columns=self.features_drop)
        return self.df
        
    def save_data(self):
        os.makedirs(self.output_path, exist_ok=True)

        output_path = os.path.join(
            self.output_path,
            "habit_data_preprocessed.csv"
        )

        self.df.to_csv(output_path, index=False)
        print(f"Preprocessed dataset saved at:\n{output_path}")

        return self.df
