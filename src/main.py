from preprocessing import HabitPreprocessing
from split import Habbitdata_Split

preprocessor = HabitPreprocessing(
    input_path="/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/raw/habit_failure_dataset_industry_ready_2000.csv",
    output_path="/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/preprocessed"
)

preprocessor.load()
preprocessor.clean_features()
preprocessor.save_data()


splitter = Habbitdata_Split(
    input_path="/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/preprocessed/habit_data_preprocessed.csv",
    output_path="/Users/siddharthaganguli/Desktop/Habit-tracker-main/data/splits"
)

splitter.load_data()
splitter.split_data()
splitter.save_data()
