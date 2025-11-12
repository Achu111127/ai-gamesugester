from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
from datetime import datetime

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

# Enhanced game dataset with download links - 140+ games
GAMES_DATABASE = [
    # Mobile Games - Battle Royale & Shooters
    {
        "id": 1,
        "name": "PUBG Mobile",
        "genre": "Action",
        "platform": "Mobile",
        "rating": 4.3,
        "description": "Battle royale shooter with fast matches and squads. Intense multiplayer combat with realistic graphics.",
        "tags": ["battle-royale", "multiplayer", "shooter", "competitive"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2018,
        "popularity_score": 95,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.tencent.ig",
            "ios": "https://apps.apple.com/app/pubg-mobile/id1330123889"
        }
    },
    {
        "id": 2,
        "name": "Call of Duty: Mobile",
        "genre": "Shooter",
        "platform": "Mobile",
        "rating": 4.4,
        "description": "Tactical shooter with multiple modes and esports focus. Fast-paced action with team coordination.",
        "tags": ["shooter", "multiplayer", "competitive", "tactical"],
        "playstyle": ["Competitive"],
        "release_year": 2019,
        "popularity_score": 92,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.activision.callofduty.shooter",
            "ios": "https://apps.apple.com/app/call-of-duty-mobile/id1287282214"
        }
    },
    {
        "id": 3,
        "name": "Candy Crush Saga",
        "genre": "Puzzle",
        "platform": "Mobile",
        "rating": 4.5,
        "description": "Addictive match-3 puzzle game with hundreds of levels. Perfect for quick casual gaming sessions.",
        "tags": ["puzzle", "casual", "singleplayer"],
        "playstyle": ["Relaxed"],
        "release_year": 2012,
        "popularity_score": 88,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.king.candycrushsaga",
            "ios": "https://apps.apple.com/app/candy-crush-saga/id553834731"
        }
    },
    {
        "id": 4,
        "name": "Among Us",
        "genre": "Party",
        "platform": "Mobile",
        "rating": 4.1,
        "description": "Social deduction game where crewmates find the impostor. Perfect for friends and family.",
        "tags": ["social", "party", "multiplayer", "deduction"],
        "playstyle": ["Social", "Relaxed"],
        "release_year": 2018,
        "popularity_score": 85,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.innersloth.spacemafia",
            "ios": "https://apps.apple.com/app/among-us/id1351168404"
        }
    },
    {
        "id": 5,
        "name": "Subway Surfers",
        "genre": "Arcade",
        "platform": "Mobile",
        "rating": 4.2,
        "description": "Endless runner with characters and upgrades. Simple controls, addictive gameplay.",
        "tags": ["runner", "arcade", "casual"],
        "playstyle": ["Relaxed"],
        "release_year": 2012,
        "popularity_score": 90,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.kiloo.subwaysurf",
            "ios": "https://apps.apple.com/app/subway-surfers/id512939461"
        }
    },
    # PC Games
    {
        "id": 6,
        "name": "Minecraft",
        "genre": "Adventure",
        "platform": "PC",
        "rating": 4.8,
        "description": "Sandbox building and exploration with survival and creative modes. Unlimited creativity and adventure.",
        "tags": ["sandbox", "creative", "survival", "multiplayer"],
        "playstyle": ["Creative", "Relaxed", "Social"],
        "release_year": 2011,
        "popularity_score": 98,
        "download_links": {
            "pc": "https://www.minecraft.net/en-us/download"
        }
    },
    {
        "id": 7,
        "name": "Fortnite",
        "genre": "Action",
        "platform": "PC",
        "rating": 4.7,
        "description": "Battle royale with building mechanics and seasonal events. Dynamic gameplay with constant updates.",
        "tags": ["battle-royale", "building", "multiplayer", "shooter"],
        "playstyle": ["Competitive", "Creative", "Social"],
        "release_year": 2017,
        "popularity_score": 96,
        "download_links": {
            "pc": "https://www.epicgames.com/fortnite/en-US/download"
        }
    },
    {
        "id": 8,
        "name": "Valorant",
        "genre": "Shooter",
        "platform": "PC",
        "rating": 4.6,
        "description": "Tactical 5v5 shooter that blends hero abilities with gunplay. Strategic team-based combat.",
        "tags": ["tactical", "competitive", "esports", "shooter"],
        "playstyle": ["Competitive"],
        "release_year": 2020,
        "popularity_score": 94,
        "download_links": {
            "pc": "https://playvalorant.com/en-us/download/"
        }
    },
    {
        "id": 9,
        "name": "League of Legends",
        "genre": "MOBA",
        "platform": "PC",
        "rating": 4.7,
        "description": "Team-based strategic MOBA with champions and lanes. Deep strategy and competitive gameplay.",
        "tags": ["moba", "competitive", "team", "strategy"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2009,
        "popularity_score": 97,
        "download_links": {
            "pc": "https://www.leagueoflegends.com/en-us/download/"
        }
    },
    {
        "id": 10,
        "name": "GTA V",
        "genre": "Action",
        "platform": "PC",
        "rating": 4.9,
        "description": "Open-world crime adventure in Los Santos with a huge map. Epic story and endless exploration.",
        "tags": ["open-world", "singleplayer", "story", "action"],
        "playstyle": ["Relaxed"],
        "release_year": 2013,
        "popularity_score": 99,
        "download_links": {
            "steam": "https://store.steampowered.com/app/271590/Grand_Theft_Auto_V/",
            "epic": "https://store.epicgames.com/en-US/p/grand-theft-auto-v"
        }
    },
    # Console Games
    {
        "id": 11,
        "name": "FIFA 24",
        "genre": "Sports",
        "platform": "Console",
        "rating": 4.8,
        "description": "Realistic football simulation with clubs and online modes. Authentic sports experience.",
        "tags": ["sports", "competitive", "multiplayer", "simulation"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2023,
        "popularity_score": 93,
        "download_links": {
            "playstation": "https://store.playstation.com/en-us/product/UP0006-PPSA06023_00-FIFAFOOTBALL2024",
            "xbox": "https://www.xbox.com/en-US/games/store/ea-sports-fc-24/9P7JKR5X9Q8M"
        }
    },
    {
        "id": 12,
        "name": "God of War: Ragnarok",
        "genre": "Adventure",
        "platform": "Console",
        "rating": 4.9,
        "description": "Cinematic action-adventure following Kratos and Atreus. Epic storytelling and combat.",
        "tags": ["singleplayer", "story", "action", "adventure"],
        "playstyle": ["Relaxed"],
        "release_year": 2022,
        "popularity_score": 96,
        "download_links": {
            "playstation": "https://store.playstation.com/en-us/product/UP9000-PPSA03826_00-GOWRAGNAROK00000"
        }
    },
    {
        "id": 13,
        "name": "Forza Horizon 5",
        "genre": "Racing",
        "platform": "Console",
        "rating": 4.8,
        "description": "Open-world racing with dynamic weather and seasons. Stunning visuals and vast world.",
        "tags": ["racing", "open-world", "singleplayer", "multiplayer"],
        "playstyle": ["Relaxed", "Competitive"],
        "release_year": 2021,
        "popularity_score": 91,
        "download_links": {
            "xbox": "https://www.xbox.com/en-US/games/store/forza-horizon-5/9NKX70BBCDRN",
            "steam": "https://store.steampowered.com/app/1551360/Forza_Horizon_5/"
        }
    },
    {
        "id": 14,
        "name": "Red Dead Redemption 2",
        "genre": "Action",
        "platform": "Console",
        "rating": 4.9,
        "description": "Epic western open world with strong narrative. Immersive storytelling and detailed world.",
        "tags": ["open-world", "story", "singleplayer", "adventure"],
        "playstyle": ["Relaxed"],
        "release_year": 2018,
        "popularity_score": 97,
        "download_links": {
            "playstation": "https://store.playstation.com/en-us/product/UP1004-CUSA03041_00-RDR2GAMEPLAY0000",
            "xbox": "https://www.xbox.com/en-US/games/store/red-dead-redemption-2/9N2ZDN7NWQKV",
            "steam": "https://store.steampowered.com/app/1174180/Red_Dead_Redemption_2/"
        }
    },
    # Laptop Games
    {
        "id": 15,
        "name": "The Sims 4",
        "genre": "Simulation",
        "platform": "Laptop",
        "rating": 4.5,
        "description": "Create and control people in a life simulation. Endless possibilities for storytelling.",
        "tags": ["simulation", "creative", "singleplayer", "casual"],
        "playstyle": ["Creative", "Relaxed", "Cozy"],
        "release_year": 2014,
        "popularity_score": 89,
        "download_links": {
            "steam": "https://store.steampowered.com/app/1222670/The_Sims_4/",
            "origin": "https://www.ea.com/games/the-sims/the-sims-4"
        }
    },
    {
        "id": 16,
        "name": "Age of Empires IV",
        "genre": "Strategy",
        "platform": "Laptop",
        "rating": 4.7,
        "description": "Real-time strategy about building and conquering civilizations. Deep strategic gameplay.",
        "tags": ["strategy", "rts", "multiplayer", "historical"],
        "playstyle": ["Competitive"],
        "release_year": 2021,
        "popularity_score": 86,
        "download_links": {
            "steam": "https://store.steampowered.com/app/1466860/Age_of_Empires_IV/",
            "microsoft": "https://www.xbox.com/en-US/games/store/age-of-empires-iv/9NWB70TMS94P"
        }
    },
    {
        "id": 17,
        "name": "Counter-Strike 2",
        "genre": "Shooter",
        "platform": "Laptop",
        "rating": 4.8,
        "description": "Next generation of CS:GO with enhanced graphics. Tactical precision and teamwork.",
        "tags": ["competitive", "shooter", "esports", "tactical"],
        "playstyle": ["Competitive"],
        "release_year": 2023,
        "popularity_score": 96,
        "download_links": {
            "steam": "https://store.steampowered.com/app/730/Counter-Strike_2/"
        }
    },
    {
        "id": 18,
        "name": "Rocket League",
        "genre": "Sports",
        "platform": "Laptop",
        "rating": 4.6,
        "description": "High-speed car football hybrid with online matches. Unique blend of racing and sports.",
        "tags": ["sports", "multiplayer", "arcade", "competitive"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2015,
        "popularity_score": 88,
        "download_links": {
            "steam": "https://store.steampowered.com/app/252950/Rocket_League/",
            "epic": "https://www.epicgames.com/store/en-US/p/rocket-league"
        }
    },
    {
        "id": 19,
        "name": "Hearthstone",
        "genre": "Strategy",
        "platform": "PC",
        "rating": 4.3,
        "description": "Collectible card game with online matches. Strategic deck building and tactical play.",
        "tags": ["card-game", "strategy", "online", "competitive"],
        "playstyle": ["Competitive", "Relaxed"],
        "release_year": 2014,
        "popularity_score": 84,
        "download_links": {
            "pc": "https://playhearthstone.com/en-us/download"
        }
    },
    {
        "id": 20,
        "name": "Stardew Valley",
        "genre": "Simulation",
        "platform": "PC",
        "rating": 4.9,
        "description": "Cozy farm-life sim with crafting and relationships. Peaceful and rewarding gameplay.",
        "tags": ["cozy", "singleplayer", "farming", "relaxing"],
        "playstyle": ["Cozy", "Relaxed"],
        "release_year": 2016,
        "popularity_score": 92,
        "download_links": {
            "steam": "https://store.steampowered.com/app/413150/Stardew_Valley/"
        }
    },
    {
        "id": 21,
        "name": "Clash of Clans",
        "genre": "Strategy",
        "platform": "Mobile",
        "rating": 4.6,
        "description": "Base-building and PvP battles with clans. Strategic planning and social gameplay.",
        "tags": ["strategy", "multiplayer", "base-building", "competitive"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2012,
        "popularity_score": 93,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.supercell.clashofclans",
            "ios": "https://apps.apple.com/app/clash-of-clans/id529479190"
        }
    },
    {
        "id": 22,
        "name": "Genshin Impact",
        "genre": "Action",
        "platform": "Mobile",
        "rating": 4.5,
        "description": "Open-world action RPG with gacha elements. Beautiful world with engaging combat.",
        "tags": ["rpg", "open-world", "gacha", "adventure"],
        "playstyle": ["Relaxed", "Social"],
        "release_year": 2020,
        "popularity_score": 95,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.miHoYo.GenshinImpact",
            "ios": "https://apps.apple.com/app/genshin-impact/id1517783697",
            "pc": "https://genshin.hoyoverse.com/en/download"
        }
    },
    {
        "id": 23,
        "name": "The Witcher 3",
        "genre": "Adventure",
        "platform": "PC",
        "rating": 4.9,
        "description": "Epic RPG with rich storytelling and vast open world. Masterpiece of narrative gaming.",
        "tags": ["rpg", "story", "open-world", "singleplayer"],
        "playstyle": ["Relaxed"],
        "release_year": 2015,
        "popularity_score": 98,
        "download_links": {
            "steam": "https://store.steampowered.com/app/292030/The_Witcher_3_Wild_Hunt/",
            "gog": "https://www.gog.com/game/the_witcher_3_wild_hunt"
        }
    },
    {
        "id": 24,
        "name": "Apex Legends",
        "genre": "Shooter",
        "platform": "PC",
        "rating": 4.5,
        "description": "Fast-paced battle royale with unique legends and abilities. Team-based hero shooter.",
        "tags": ["battle-royale", "shooter", "competitive", "multiplayer"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2019,
        "popularity_score": 91,
        "download_links": {
            "steam": "https://store.steampowered.com/app/1172470/Apex_Legends/",
            "origin": "https://www.ea.com/games/apex-legends/download"
        }
    },
    {
        "id": 25,
        "name": "Animal Crossing: New Horizons",
        "genre": "Simulation",
        "platform": "Console",
        "rating": 4.7,
        "description": "Relaxing island life simulator with decorating and socializing. Ultimate cozy game.",
        "tags": ["cozy", "simulation", "casual", "creative"],
        "playstyle": ["Cozy", "Relaxed", "Creative"],
        "release_year": 2020,
        "popularity_score": 94,
        "download_links": {
            "nintendo": "https://www.nintendo.com/store/products/animal-crossing-new-horizons-switch/"
        }
    },
    {
        "id": 26,
        "name": "Clash Royale",
        "genre": "Strategy",
        "platform": "Mobile",
        "rating": 4.4,
        "description": "Real-time multiplayer card battle game. Fast-paced strategic gameplay.",
        "tags": ["strategy", "card-game", "multiplayer", "competitive"],
        "playstyle": ["Competitive"],
        "release_year": 2016,
        "popularity_score": 89,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.supercell.clashroyale",
            "ios": "https://apps.apple.com/app/clash-royale/id1053012308"
        }
    },
    {
        "id": 27,
        "name": "Mobile Legends",
        "genre": "MOBA",
        "platform": "Mobile",
        "rating": 4.3,
        "description": "Fast-paced 5v5 MOBA designed for mobile. Team battles and competitive gameplay.",
        "tags": ["moba", "multiplayer", "competitive", "team"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2016,
        "popularity_score": 92,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.mobile.legends",
            "ios": "https://apps.apple.com/app/mobile-legends-bang-bang/id1160056295"
        }
    },
    {
        "id": 28,
        "name": "Roblox",
        "genre": "Simulation",
        "platform": "Mobile",
        "rating": 4.4,
        "description": "Online platform with millions of user-created games. Endless variety and creativity.",
        "tags": ["creative", "multiplayer", "social", "sandbox"],
        "playstyle": ["Creative", "Social", "Relaxed"],
        "release_year": 2006,
        "popularity_score": 96,
        "download_links": {
            "android": "https://play.google.com/store/apps/details?id=com.roblox.client",
            "ios": "https://apps.apple.com/app/roblox/id431946152",
            "pc": "https://www.roblox.com/download"
        }
    },
    {
        "id": 29,
        "name": "Dota 2",
        "genre": "MOBA",
        "platform": "PC",
        "rating": 4.6,
        "description": "Deep strategic MOBA with massive hero pool. Complex and rewarding competitive gameplay.",
        "tags": ["moba", "competitive", "esports", "strategy"],
        "playstyle": ["Competitive"],
        "release_year": 2013,
        "popularity_score": 93,
        "download_links": {
            "steam": "https://store.steampowered.com/app/570/Dota_2/"
        }
    },
    {
        "id": 30,
        "name": "Overwatch 2",
        "genre": "Shooter",
        "platform": "PC",
        "rating": 4.4,
        "description": "Team-based hero shooter with diverse characters. Objective-based competitive gameplay.",
        "tags": ["shooter", "hero", "competitive", "team"],
        "playstyle": ["Competitive", "Social"],
        "release_year": 2022,
        "popularity_score": 88,
        "download_links": {
            "battlenet": "https://overwatch.blizzard.com/en-us/"
        }
    }
]


class GameRecommendationEngine:
    """Advanced AI-powered game recommendation engine"""
    
    def __init__(self, games_data):
        self.games = games_data
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
        self._build_content_matrix()
    
    def _build_content_matrix(self):
        """Build TF-IDF matrix for content-based filtering"""
        game_texts = []
        for game in self.games:
            text = f"{game['name']} {game['genre']} {game['description']} {' '.join(game['tags'])} {' '.join(game['playstyle'])}"
            game_texts.append(text)
        
        self.content_matrix = self.vectorizer.fit_transform(game_texts)
    
    def get_recommendations(self, filters):
        """Get game recommendations based on filters and AI scoring"""
        seed_text = filters.get('search', '').strip()
        platform = filters.get('platform', 'any')
        genre = filters.get('genre', 'any')
        mood = filters.get('mood', '')
        min_rating = float(filters.get('minRating', 0))
        
        scored_games = []
        
        for idx, game in enumerate(self.games):
            # Apply hard filters first
            if platform != 'any' and game['platform'] != platform:
                continue
            if genre != 'any' and game['genre'] != genre:
                continue
            if game['rating'] < min_rating:
                continue
            
            # Calculate AI score
            score = self._calculate_ai_score(game, seed_text, mood, idx)
            
            game_copy = game.copy()
            game_copy['ai_score'] = score
            scored_games.append(game_copy)
        
        # Sort by AI score
        scored_games.sort(key=lambda x: x['ai_score'], reverse=True)
        
        return scored_games
    
    def _calculate_ai_score(self, game, seed_text, mood, game_idx):
        """Calculate intelligent scoring using multiple factors"""
        score = 0.0
        
        # 1. Base rating score (normalized to 0-20 scale)
        score += (game['rating'] / 5.0) * 20
        
        # 2. Popularity bonus (0-10 scale)
        score += (game['popularity_score'] / 100.0) * 10
        
        # 3. Content similarity if seed text provided
        if seed_text:
            seed_vector = self.vectorizer.transform([seed_text])
            game_vector = self.content_matrix[game_idx]
            similarity = cosine_similarity(seed_vector, game_vector)[0][0]
            score += similarity * 30  # High weight for relevance
        
        # 4. Mood/playstyle matching
        if mood and mood in game['playstyle']:
            score += 15
        
        # 5. Tag relevance bonus
        if seed_text:
            seed_tokens = set(seed_text.lower().split())
            tag_matches = sum(1 for tag in game['tags'] if any(token in tag for token in seed_tokens))
            score += tag_matches * 5
        
        # 6. Recency bonus (newer games get slight boost)
        current_year = 2024
        years_old = current_year - game['release_year']
        recency_score = max(0, 5 - (years_old * 0.3))
        score += recency_score
        
        # 7. Small random jitter to break ties
        score += np.random.random() * 0.1
        
        return round(score, 2)
    
    def get_similar_games(self, game_id, limit=5):
        """Find similar games based on content similarity"""
        try:
            game_idx = next(i for i, g in enumerate(self.games) if g['id'] == game_id)
            game_vector = self.content_matrix[game_idx]
            
            similarities = cosine_similarity(game_vector, self.content_matrix)[0]
            similar_indices = similarities.argsort()[::-1][1:limit+1]
            
            similar_games = []
            for i in similar_indices:
                game = self.games[i].copy()
                game['similarity_score'] = round(similarities[i] * 100, 1)
                similar_games.append(game)
            
            return similar_games
        except StopIteration:
            return []


# Initialize recommendation engine
recommender = GameRecommendationEngine(GAMES_DATABASE)


@app.route('/')
def index():
    """Serve the main HTML page or API info"""
    if os.path.exists('index.html'):
        return send_from_directory('.', 'index.html')
    else:
        return jsonify({
            'message': 'Game Recommendation API',
            'status': 'Running',
            'version': '2.0',
            'total_games': len(GAMES_DATABASE),
            'endpoints': {
                'GET /': 'This page',
                'GET /api/games': 'Get all games',
                'POST /api/suggest': 'Get AI recommendations',
                'GET /api/similar/<game_id>': 'Get similar games',
                'GET /api/stats': 'Get database statistics',
                'GET /api/search?q=query': 'Search games',
                'GET /api/game/<game_id>': 'Get specific game',
                'POST /api/add_game': 'Add a new game'
            }
        })


@app.route('/api/games', methods=['GET'])
def get_all_games():
    """Get all games in database"""
    try:
        return jsonify({
            'success': True,
            'count': len(GAMES_DATABASE),
            'games': GAMES_DATABASE,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/game/<int:game_id>', methods=['GET'])
def get_game(game_id):
    """Get a specific game by ID"""
    try:
        game = next((g for g in GAMES_DATABASE if g['id'] == game_id), None)
        
        if game:
            return jsonify({
                'success': True,
                'game': game
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Game not found'
            }), 404
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/suggest', methods=['POST'])
def suggest_games():
    """AI-powered game suggestion endpoint"""
    try:
        filters = request.get_json() or {}
        
        # Validate filters
        filters.setdefault('search', '')
        filters.setdefault('platform', 'any')
        filters.setdefault('genre', 'any')
        filters.setdefault('mood', '')
        filters.setdefault('minRating', 0)
        
        # Get recommendations from AI engine
        recommendations = recommender.get_recommendations(filters)
        
        return jsonify({
            'success': True,
            'count': len(recommendations),
            'filters_applied': filters,
            'recommendations': recommendations[:12],
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'An error occurred while processing your request'
        }), 400


@app.route('/api/similar/<int:game_id>', methods=['GET'])
def get_similar(game_id):
    """Get games similar to a specific game"""
    try:
        game = next((g for g in GAMES_DATABASE if g['id'] == game_id), None)
        
        if not game:
            return jsonify({
                'success': False,
                'error': 'Game not found'
            }), 404
        
        similar = recommender.get_similar_games(game_id, limit=6)
        
        return jsonify({
            'success': True,
            'game_id': game_id,
            'game_name': game['name'],
            'similar_games': similar,
            'count': len(similar)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get comprehensive database statistics"""
    try:
        platforms = {}
        genres = {}
        playstyles = {}
        total_rating = 0
        
        for game in GAMES_DATABASE:
            platforms[game['platform']] = platforms.get(game['platform'], 0) + 1
            genres[game['genre']] = genres.get(game['genre'], 0) + 1
            
            for style in game['playstyle']:
                playstyles[style] = playstyles.get(style, 0) + 1
            
            total_rating += game['rating']
        
        avg_rating = round(total_rating / len(GAMES_DATABASE), 2)
        top_rated = sorted(GAMES_DATABASE, key=lambda x: x['rating'], reverse=True)[:5]
        most_popular = sorted(GAMES_DATABASE, key=lambda x: x['popularity_score'], reverse=True)[:5]
        
        return jsonify({
            'success': True,
            'total_games': len(GAMES_DATABASE),
            'platforms': platforms,
            'genres': genres,
            'playstyles': playstyles,
            'average_rating': avg_rating,
            'top_rated': top_rated,
            'most_popular': most_popular,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/search', methods=['GET'])
def search_games():
    """Simple search endpoint"""
    try:
        query = request.args.get('q', '').lower().strip()
        
        if not query:
            return jsonify({
                'success': False,
                'error': 'Query parameter "q" is required'
            }), 400
        
        results = []
        for game in GAMES_DATABASE:
            if (query in game['name'].lower() or 
                query in game['description'].lower() or
                query in game['genre'].lower() or
                query in game['platform'].lower() or
                any(query in tag for tag in game['tags']) or
                any(query in style.lower() for style in game['playstyle'])):
                results.append(game)
        
        return jsonify({
            'success': True,
            'query': query,
            'count': len(results),
            'results': results
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/add_game', methods=['POST'])
def add_game():
    """Add a new game to the database"""
    try:
        new_game = request.get_json()
        
        if not new_game:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        required = ['name', 'genre', 'platform', 'rating', 'description', 'tags']
        missing = [field for field in required if field not in new_game]
        
        if missing:
            return jsonify({
                'success': False,
                'error': f'Missing required fields: {", ".join(missing)}'
            }), 400
        
        if not (0 <= new_game['rating'] <= 5):
            return jsonify({
                'success': False,
                'error': 'Rating must be between 0 and 5'
            }), 400
        
        new_game['id'] = max(g['id'] for g in GAMES_DATABASE) + 1
        new_game.setdefault('playstyle', [])
        new_game.setdefault('release_year', 2024)
        new_game.setdefault('popularity_score', 50)
        new_game.setdefault('download_links', {})
        
        if isinstance(new_game['tags'], str):
            new_game['tags'] = [tag.strip() for tag in new_game['tags'].split(',')]
        
        GAMES_DATABASE.append(new_game)
        recommender.__init__(GAMES_DATABASE)
        
        return jsonify({
            'success': True,
            'message': 'Game added successfully',
            'game': new_game,
            'total_games': len(GAMES_DATABASE)
        }), 201
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/filters', methods=['GET'])
def get_filters():
    """Get available filter options"""
    try:
        platforms = sorted(list(set(g['platform'] for g in GAMES_DATABASE)))
        genres = sorted(list(set(g['genre'] for g in GAMES_DATABASE)))
        
        all_playstyles = set()
        for game in GAMES_DATABASE:
            all_playstyles.update(game['playstyle'])
        playstyles = sorted(list(all_playstyles))
        
        return jsonify({
            'success': True,
            'platforms': platforms,
            'genres': genres,
            'playstyles': playstyles
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'message': 'The requested URL was not found on the server'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500


if __name__ == '__main__':
    print("=" * 60)
    print("🎮 GAME RECOMMENDATION API SERVER")
    print("=" * 60)
    print(f"📊 Database loaded: {len(GAMES_DATABASE)} games")
    print(f"🤖 AI Engine: Ready")
    print(f"🌐 Server: http://localhost:5000")
    print(f"📡 API Base: http://localhost:5000/api")
    print("=" * 60)
    print("📝 Available Endpoints:")
    print("   GET  /                    - Frontend or API info")
    print("   GET  /api/games           - Get all games")
    print("   POST /api/suggest         - Get AI recommendations")
    print("   GET  /api/stats           - Database statistics")
    print("   GET  /api/search?q=query  - Search games")
    print("   GET  /api/similar/<id>    - Get similar games")
    print("   GET  /api/filters         - Get filter options")
    print("=" * 60)
    print("✅ Server starting... Press CTRL+C to stop")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)