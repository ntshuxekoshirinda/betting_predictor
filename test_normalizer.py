from team_normalizer import TeamNameNormalizer

# Test setup
normalizer = TeamNameNormalizer()
# Mock canonical list if testing without active DB connection
normalizer.canonical_teams = [
    "Arsenal", "Chelsea", "Manchester City", "Manchester United", 
    "Tottenham", "Wolverhampton Wanderers", "Brighton and Hove Albion"
]

test_api_names = [
    "Man City", 
    "Man Utd", 
    "Tottenham Hotspur", 
    "Wolves", 
    "Brighton"
]

print("--- RAPIDFUZZ TEAM NAME MATCHING ---")
for raw in test_api_names:
    normalized = normalizer.normalize(raw)
    print(f"API Name: '{raw}'  --->  DB Name: '{normalized}'")