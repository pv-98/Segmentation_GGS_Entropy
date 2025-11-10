import os
import pandas as pd
from typing import Dict


class HexoskinDataLoader:
    """
    Loads all user trip data (ECG, ABD, THO, ACC) from a nested directory structure.
    """

    def __init__(self, base_dir: str):
        """
        Args:
            base_dir (str): Path to the 'Hexoskin_all_42' folder.
        """
        self.base_dir = base_dir

    def _load_file(self, file_path: str) -> pd.DataFrame:
        """Safely loads a CSV file into a DataFrame."""
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            print(f" Failed to load file {file_path}: {e}")
            return pd.DataFrame()

    def _find_signal_file(self, trip_path: str, signal_name: str):
        """
        Finds the first CSV file matching the given signal type in a trip folder.
        
        """
        for file in os.listdir(trip_path):
            if file.lower().startswith(signal_name.lower()) and file.endswith(".csv"):
                return os.path.join(trip_path, file)
        return None

    def load_all_users(self) -> Dict[str, Dict[str, Dict[str, pd.DataFrame]]]:
        """
        Scans all users and trips under the base directory.
        Returns nested dictionary:
            data[user][trip][signal_type] = DataFrame
        """
        all_data = {}
        users = [d for d in os.listdir(self.base_dir) if d.startswith("user_")]

        for user in users:
            user_path = os.path.join(self.base_dir, user)
            if not os.path.isdir(user_path):
                continue

            print(f"\n Loading data for {user}...")
            user_data = {}
            trips = [d for d in os.listdir(user_path) if d.startswith("Trip_")]

            for trip in trips:
                trip_path = os.path.join(user_path, trip)
                if not os.path.isdir(trip_path):
                    continue

                print(f" Processing {trip}...")
                trip_data = {}

                for signal_type in ["ecg", "abd", "tho", "acc"]:
                    file_path = self._find_signal_file(trip_path, signal_type)
                    if file_path:
                        trip_data[signal_type] = self._load_file(file_path)
                    else:
                        print(f"  Missing {signal_type.upper()} file in {trip_path}")
                        trip_data[signal_type] = pd.DataFrame()

                user_data[trip] = trip_data
            all_data[user] = user_data

        print("\n Finished loading all user trip data.")
        return all_data
