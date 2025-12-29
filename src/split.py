from sklearn.model_selection import train_test_split
import pandas as pd
import os 

class Habbitdata_Split:
    def __init__(self, input_path, output_path, test_size=0.2, random_state=42):
        self.input_path = input_path
        self.output_path = output_path
        self.test_size = test_size
        self.random_state = random_state
        self.target = "skip_habit_tomorrow"

    def load_data(self):
        self.df = pd.read_csv(self.input_path)
        return self.df

    def split_data(self):
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        return self.X_train, self.X_test, self.y_train, self.y_test

    def save_data(self):
        os.makedirs(self.output_path, exist_ok=True)

        self.X_train.to_csv(os.path.join(self.output_path, "X_train.csv"), index=False)
        self.X_test.to_csv(os.path.join(self.output_path, "X_test.csv"), index=False)
        self.y_train.to_csv(os.path.join(self.output_path, "y_train.csv"), index=False)
        self.y_test.to_csv(os.path.join(self.output_path, "y_test.csv"), index=False)

        print("Train-test split completed and saved successfully.")

        return self.X_train, self.X_test, self.y_train, self.y_test

