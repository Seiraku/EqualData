# EqualData Project

## Overview
EqualData is a Streamlit application designed to serve as an observatory for human rights. It allows users to visualize data related to human rights indicators and provides functionality to categorize text based on the Universal Declaration of Human Rights (DUDH).

## Project Structure
```
EqualData
├── src
│   ├── app.py                # Main entry point of the application
│   ├── classifier.py         # Logic for categorizing text based on DUDH
│   └── utils
│       ├── data_loader.py    # Functions for loading data from various sources
│       ├── visualizer.py     # Functions for data visualization
│       └── gemini_service.py  # Interactions with the Gemini service
├── data
│   ├── DUDH.txt             # Text of the Universal Declaration of Human Rights
│   └── example_data.csv      # Example CSV data for testing
├── tests
│   └── test_classifier.py     # Unit tests for classifier functionality
├── requirements.txt           # Project dependencies
├── .env.example               # Template for environment variables
└── README.md                  # Project documentation
```

## Installation
1. Clone the repository:
   ```
   git clone <repository-url>
   cd EqualData
   ```

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

3. Set up environment variables by copying `.env.example` to `.env` and filling in the necessary values.

## Usage
To run the application, execute the following command:
```
streamlit run src/app.py
```

## Features
- Load and visualize human rights data.
- Categorize input text based on the articles of the Universal Declaration of Human Rights.
- Sort data using the Gemini service.

## Testing
To run the tests for the classifier, use:
```
pytest tests/test_classifier.py
```

## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for details.