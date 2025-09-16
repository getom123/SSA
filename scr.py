#pip install pandas numpy textblob matplotlib seaborn wordcloud nltk
import pandas as pd
import numpy as np
import re
import string
from textblob import TextBlob
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import warnings
import datetime
warnings.filterwarnings('ignore')

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

class SocialMediaSentimentAnalyzer:
    def __init__(self):
        self.data = None
        self.stop_words = set(stopwords.words('english'))
        # Add Nigeria-specific stopwords and names
        self.stop_words.update(['tinubu', 'bola', 'ahmed', 'president', 'nigerian', 'nigeria', 'government', 
                               'people', 'like', 'just', 'get', 'go', 'know', 'think', 'time', 'see', 'really',
                               'will', 'one', 'now', 'want', 'can', 'still', 'even', 'also', 'much', 'many',
                               'make', 'said', 'say', 'year', 'years', 'new', 'good', 'great', 'need', 'way',
                               'well', 'first', 'last', 'day', 'days', 'week', 'weeks', 'month', 'months',
                               'country', 'state', 'city', 'place', 'thing', 'things', 'person', 'people',
                               'man', 'woman', 'men', 'women', 'child', 'children', 'school', 'work', 'home',
                               'house', 'family', 'life', 'world', 'party', 'political', 'politics', 'election',
                               'elections', 'vote', 'voting', 'voter', 'voters', 'candidate', 'candidates',
                               'campaign', 'presidential', 'leader', 'leadership', 'office', 'minister', 'ministerial',
                               'senator', 'senatorial', 'governor', 'gubernatorial', 'local', 'federal', 'state',
                               'national', 'international', 'development', 'economic', 'economy', 'social', 'society'])
    
    def load_data(self, file_path):
        """Load manually scraped social media data from CSV file"""
        try:
            self.data = pd.read_csv(file_path)
            print(f"Data loaded successfully! Shape: {self.data.shape}")
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags (but keep the text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and remove stopwords
        tokens = word_tokenize(text)
        filtered_tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(filtered_tokens)
    
    def analyze_sentiment(self, text):
        """Analyze sentiment of text using TextBlob"""
        analysis = TextBlob(text)
        
        # Classify sentiment based on polarity
        if analysis.sentiment.polarity > 0.1:
            return 'positive'
        elif analysis.sentiment.polarity < -0.1:
            return 'negative'
        else:
            return 'neutral'
    
    def process_data(self):
        """Process the loaded data by cleaning text and analyzing sentiment"""
        if self.data is None:
            print("No data loaded. Please load data first.")
            return False
        
        print("Cleaning text data...")
        self.data['cleaned_text'] = self.data['content'].apply(self.clean_text)
        
        print("Analyzing sentiment...")
        self.data['sentiment'] = self.data['cleaned_text'].apply(self.analyze_sentiment)
        
        print("Sentiment analysis completed!")
        return True
    
    def generate_report(self):
        """Generate a comprehensive sentiment analysis report"""
        if self.data is None or 'sentiment' not in self.data.columns:
            print("Please process data first.")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        # fig.suptitle('Sentiment Analysis of Social Media Posts about Tinubu\'s 2027 Presidential Bid', 
        #             fontsize=16, fontweight='bold')
        
        # Plot 1: Sentiment distribution
        sentiment_counts = self.data['sentiment'].value_counts()
        axes[0, 0].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', 
                      colors=['#ff9999', '#66b3ff', '#99ff99'])
        axes[0, 0].set_title('Sentiment Distribution')
        
        # Plot 2: Sentiment by platform
        if 'platform' in self.data.columns:
            platform_sentiment = pd.crosstab(self.data['platform'], self.data['sentiment'])
            platform_sentiment.plot(kind='bar', ax=axes[0, 1], color=['#ff9999', '#66b3ff', '#99ff99'])
            axes[0, 1].set_title('Sentiment by Platform')
            axes[0, 1].tick_params(axis='x', rotation=45)
            axes[0, 1].legend(title='Sentiment')
        
        # Plot 3: Word cloud for positive sentiment
        positive_text = ' '.join(self.data[self.data['sentiment'] == 'positive']['cleaned_text'])
        if positive_text.strip():
            wordcloud_positive = WordCloud(width=400, height=300, background_color='white').generate(positive_text)
            axes[1, 0].imshow(wordcloud_positive, interpolation='bilinear')
            axes[1, 0].set_title('Positive Sentiment Word Cloud')
            axes[1, 0].axis('off')
        
        # Plot 4: Word cloud for negative sentiment
        negative_text = ' '.join(self.data[self.data['sentiment'] == 'negative']['cleaned_text'])
        if negative_text.strip():
            wordcloud_negative = WordCloud(width=400, height=300, background_color='white').generate(negative_text)
            axes[1, 1].imshow(wordcloud_negative, interpolation='bilinear')
            axes[1, 1].set_title('Negative Sentiment Word Cloud')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print("\n" + "="*60)
        print("SENTIMENT ANALYSIS SUMMARY")
        print("="*60)
        print(f"Total posts analyzed: {len(self.data)}")
        print(f"Positive sentiments: {len(self.data[self.data['sentiment'] == 'positive'])} ({len(self.data[self.data['sentiment'] == 'positive'])/len(self.data)*100:.1f}%)")
        print(f"Negative sentiments: {len(self.data[self.data['sentiment'] == 'negative'])} ({len(self.data[self.data['sentiment'] == 'negative'])/len(self.data)*100:.1f}%)")
        print(f"Neutral sentiments: {len(self.data[self.data['sentiment'] == 'neutral'])} ({len(self.data[self.data['sentiment'] == 'neutral'])/len(self.data)*100:.1f}%)")
        
        # Show most common words by sentiment
        self.show_common_words()
    
    def show_common_words(self, n=10):
        """Display the most common words for each sentiment"""
        print("\n" + "-"*40)
        print("MOST COMMON WORDS BY SENTIMENT")
        print("-"*40)
        
        for sentiment in ['positive', 'negative', 'neutral']:
            sentiment_text = ' '.join(self.data[self.data['sentiment'] == sentiment]['cleaned_text'])
            words = word_tokenize(sentiment_text)
            word_freq = Counter(words)
            
            print(f"\nTop {n} words in {sentiment} sentiments:")
            for word, count in word_freq.most_common(n):
                print(f"{word}: {count}")
    
    def save_results(self, output_file):
        """Save the processed data with sentiment analysis to a CSV file"""
        if self.data is None or 'sentiment' not in self.data.columns:
            print("Please process data first.")
            return False
        
        try:
            self.data.to_csv(output_file, index=False)
            print(f"Results saved to {output_file}")
            return True
        except Exception as e:
            print(f"Error saving results: {e}")
            return False

# Create 250 sample data points
def create_sample_data():
    """Create sample data for demonstration"""
    platforms = ['Twitter', 'YouTube', 'Facebook', 'Blog', 'Instagram']
    users = [f'user{i}' for i in range(1, 101)]
    
    # Positive comments
    positive_comments = [
        "I fully support Tinubu for 2027! He has done well for Nigeria. #Tinubu2027",
        "Tinubu is the best leader Nigeria needs right now. His policies are working!",
        "Looking forward to seeing Tinubu continue his good work in 2027. He has my vote!",
        "Tinubu's economic policies have improved Nigeria's standing internationally.",
        "The president has shown great leadership in difficult times. #TinubuAgain",
        "Tinubu 2027 is what Nigeria needs for continued development and growth.",
        "I admire Tinubu's commitment to fighting corruption. He deserves another term.",
        "Under Tinubu, Nigeria has seen significant infrastructure development.",
        "Tinubu's administration has created more jobs than previous governments.",
        "The president's foreign policies have strengthened Nigeria's position in Africa.",
        "Tinubu understands the needs of ordinary Nigerians. He cares about the people.",
        "I trust Tinubu to lead Nigeria to greater heights in his second term.",
        "The economy is improving under Tinubu's leadership. #Tinubu2027",
        "Tinubu has kept his promises to the Nigerian people. He deserves reelection.",
        "Nigeria is safer and more secure under President Tinubu's administration.",
        "Tinubu's education policies have benefited millions of Nigerian children.",
        "The president's healthcare initiatives have saved countless lives.",
        "Tinubu has united Nigerians across ethnic and religious divides.",
        "I've never been more hopeful about Nigeria's future than under Tinubu.",
        "Tinubu's experience and wisdom are exactly what Nigeria needs now.",
        "The president's agricultural reforms have empowered rural communities.",
        "Tinubu's digital economy policies are preparing Nigeria for the future.",
        "I support Tinubu because he has the courage to make tough decisions.",
        "Nigeria's international reputation has improved under Tinubu's leadership.",
        "Tinubu is a visionary leader who sees Nigeria's potential clearly.",
        "Tinubu's infrastructure projects are transforming Nigeria for the better.",
        "The president's economic reforms are laying a strong foundation for growth.",
        "Tinubu has demonstrated exceptional leadership during global challenges.",
        "Nigeria's youth are benefiting from Tinubu's education and employment initiatives.",
        "Tinubu's administration has made significant progress in power sector reforms.",
        "The president's anti-corruption efforts are yielding positive results.",
        "Tinubu's foreign policy has enhanced Nigeria's influence globally.",
        "Under Tinubu, Nigeria has attracted more foreign investment than ever before.",
        "Tinubu's social welfare programs are helping the most vulnerable Nigerians.",
        "The president's focus on technology and innovation is creating new opportunities.",
        "Tinubu has shown remarkable resilience in facing Nigeria's challenges.",
        "Nigeria's agricultural sector has flourished under Tinubu's policies.",
        "Tinubu's commitment to democratic values strengthens Nigeria's institutions.",
        "The president's infrastructure investments are connecting communities across Nigeria.",
        "Tinubu's leadership has brought stability to previously troubled regions.",
        "Nigeria's creative industry is thriving under Tinubu's cultural policies.",
        "Tinubu's environmental initiatives are promoting sustainable development.",
        "The president's healthcare reforms are improving access to quality medical care.",
        "Tinubu's administration has made education more accessible to all Nigerians.",
        "Under Tinubu, Nigeria has achieved significant milestones in sports internationally.",
        "Tinubu's economic diversification strategy is reducing dependence on oil.",
        "The president's support for small businesses is driving economic growth.",
        "Tinubu's transparency in governance is restoring public trust.",
        "Nigeria's transportation network has improved dramatically under Tinubu.",
        "Tinubu's diplomatic skills have resolved long-standing regional conflicts.",
        "Tinubu’s administration deserves credit for beginning road rehabilitation projects.",
        "I appreciate the commitment to expanding internet connectivity across rural areas.",
        "The president has shown leadership in launching renewable energy initiatives.",
        "Efforts to streamline government procurement processes are promising.",
        "Reforms in the power sector are giving hope to many businesses.",
        "The new education policy looks like it could improve quality over time.",
        "Government’s support for small-scale farmers is a good start.",
        "Cash transfer programs to vulnerable households are making a difference.",
        "The increased attention to healthcare facilities is welcome.",
        "The president’s diplomacy has improved Nigeria’s international ties.",
        "Upgrades to the airport are modernizing travel and boosting tourism.",
        "Seeing some stability in fuel supply is a relief for many Nigerians.",
        "Officials working to reduce corruption show positive signs.",
        "The push for local manufacturing is giving entrepreneurs new opportunities.",
        "Investments in renewable energy projects are hopeful steps forward.",
        "Expanding access to clean water in underserved areas is commendable.",
        "Public transport projects are easing commuting stress in some cities.",
        "Government grants for youth entrepreneurs are encouraging innovation.",
        "The president’s transparency moves in budgeting are good to see.",
        "Allocations for maternal and child health are increasing.",
        "Digital identity and e-governance efforts are promising for traders.",
        "New irrigation schemes are helping farmers before planting season.",
        "Some regions report improved electricity reliability.",
        "Tax incentives for small businesses are boosting local economies.",
        "The initiative to improve road safety is appreciated.",
        "Free basic healthcare clinics being renovated is positive.",
        "Government’s policies to reduce import bottlenecks help local industries.",
        "Programs for women empowerment are starting to reach rural areas.",
        "Scholarships for students from underprivileged areas are good news.",
        "The president visiting flood-affected communities sends a strong message.",
        "Restoration of heritage sites shows care for cultural identity.",
        "The new tech hubs being established are a boost for the youth.",
        "Public awareness campaigns about health and hygiene are effective.",
        "Work to unclog the flooding drains in cities is being noticed.",
        "Youth engagement forums hosted by government look promising.",
        "Scholarships in STEM fields are encouraging more students to pursue science.",
        "Government’s push for local content in oil & gas is encouraging.",
        "Increasing transparency in government contracts is a welcome change.",
        "Programs to improve women’s health are receiving funding.",
        "The president’s promise to review pension payments is hopeful.",
        "Some rural communities now have better access to roads.",
        "Government partnership with NGOs is improving service delivery.",
        "Improved safety measures on major highways are helping citizens.",
        "The increase in policing in high-crime areas gives some residents hope.",
        "Government campaigns about waste management are bearing fruit.",
        "Investment in public health training is visible in some states.",
        "Empowerment of artisans and small-scale craft industries appears supported.",
        "The announcement of trade deals with neighboring countries could boost economy.",
        "Community centers and youth training facilities are being built.",
        "Citizens happy that some government promises are followed through."
    ]
    
    # Negative comments
    negative_comments = [
        "Tinubu must go! Nigeria deserves better leadership. #TinubuMustGo",
        "The economy has suffered enough under this administration. No to Tinubu 2027!",
        "We need change in 2027. Tinubu has failed Nigerians.",
        "Tinubu's policies have only benefited the rich, not ordinary Nigerians.",
        "The president has broken too many promises. We can't trust him again.",
        "Nigeria's problems have worsened under Tinubu's watch.",
        "Tinubu is too old to lead Nigeria effectively. We need younger leadership.",
        "The corruption in Tinubu's government is unacceptable.",
        "Unemployment has reached record levels under Tinubu's administration.",
        "Tinubu's handling of security issues has been disastrous.",
        "The cost of living has skyrocketed under Tinubu's government.",
        "Tinubu doesn't understand the struggles of ordinary Nigerians.",
        "We need a leader who will unite the country, not divide it further.",
        "Tinubu's health is a concern. He's not fit to lead for another term.",
        "The president's foreign trips are a waste of taxpayer money.",
        "Tinubu's economic policies have destroyed small businesses.",
        "Nigerians are suffering while Tinubu's allies get richer.",
        "The education system has deteriorated under Tinubu's watch.",
        "Healthcare facilities are in terrible shape across the country.",
        "Tinubu has failed to address the security challenges facing Nigeria.",
        "The president's infrastructure projects are poorly executed.",
        "Tinubu's government is full of incompetent appointees.",
        "We need fresh ideas, not the same old politicians like Tinubu.",
        "Tinubu represents the past, not the future of Nigeria.",
        "The 2023 elections were rigged in Tinubu's favor. We can't allow it again.",
        "Tinubu's economic policies have increased poverty across Nigeria.",
        "The president's insensitive comments have offended many Nigerians.",
        "Tinubu's administration has failed to address the rising inflation.",
        "Nigerian youth are disillusioned with Tinubu's empty promises.",
        "Tinubu's foreign policy has isolated Nigeria from important allies.",
        "The president's handling of ethnic tensions has been inadequate.",
        "Tinubu's government has mismanaged the country's resources.",
        "Corruption has increased under Tinubu's watch despite his promises.",
        "Tinubu's infrastructure projects are overpriced and underdelivered.",
        "The president's economic team lacks vision and competence.",
        "Tinubu's policies have widened the gap between rich and poor.",
        "Nigerians are tired of Tinubu's excuses for poor performance.",
        "The president's focus on politics over governance is disappointing.",
        "Tinubu's health challenges are affecting his ability to govern effectively.",
        "The administration's response to natural disasters has been slow and inadequate.",
        "Tinubu's educational policies have failed to address fundamental issues.",
        "The president's agricultural reforms have not benefited small farmers.",
        "Tinubu's digital initiatives are not reaching rural communities.",
        "The administration's environmental policies are weak and ineffective.",
        "Tinubu's social programs are poorly implemented and riddled with corruption.",
        "The president's approach to security is reactive rather than proactive.",
        "Tinubu's government has failed to diversify the economy as promised.",
        "The administration's transparency initiatives are merely for show.",
        "Tinubu's foreign investments have not translated to local job creation.",
        "The president's infrastructure focus neglects critical social services.",
        "Removing the fuel subsidy was a disaster — petrol prices now eat up wages before food is bought.",
        "Tinubu promised relief, but inflation is making life unbearable for Nigerians now.",
        "Cash transfers are temporary bandaids — not fixes for years of neglect and misuse.",
        "Transport fares have tripled since subsidy removal; how are people supposed to commute?",
        "Government says subsidy was unsustainable — what about the poor households who now suffer?",
        "Tinubu’s reforms seem to benefit elites, while ordinary Nigerians face hunger and hardship.",
        "The cost of school fees, food, and fuel all shot up at once — where is the government safety net?",
        "Tinubu claimed subsidy removal would reduce corruption, but people see no accountability.",
        "We were told fuel subsidy removal would improve infrastructure — but roads and hospitals are still broken.",
        "The president says he's fixing the economy — but my food costs more than my rent now.",
        "Labor unions had to strike for the government to hear the suffering of Nigerians after reforms. #EndBadGovernance",
        "Tinubu’s removal of subsidy without adequate planning caused massive transport chaos.",
        "What good is economic reform if pensions are worthless and salaries stagnate?",
        "The rural poor are hit worst: fuel removal means school, market, clinic too far and too costly.",
        "Tinubu argues the subsidy was benefiting neighbouring countries — but what about cabin pressure at home?",
        "The subsidy removal feels like government abandoned its citizens in exchange for fiscal headlines.",
        "Inflation hits hardest for mothers trying to feed their children — nothing seems to get better.",
        "They promised strong naira, but prices doubled and people are borrowing to eat.",
        "Every trip to the hospital costs more now — fuel removal cascades into every part of life.",
        "Small businesses collapse: transport and input costs are now too high to stay afloat.",
        "Tinubu defended removal, but ordinary Nigerians see no benefit — just higher poverty.",
        "We were voters, not experiments — subsidy removal was handled without our consent.",
        "Economists praised the move but my family can't afford to travel to work anymore.",
        "The subsidy was removed; services remain broken. Hospitals, schools, water — all still failing.",
        "Government says reforms are long term; we’re stuck short term — hungry, jobless, desperate.",
        "They said removal would free funds for education and health — so why are those sectors worse off?",
        "Tinubu acts boldly, but bold without compassion is cruelty in times of hardship.",
        "They increased cash transfers but it doesn’t cover inflated food, fuel and transport costs.",
        "Petrol is expensive; so is diesel; generators are now luxury — power failure is constant.",
        "People walk long distances to avoid transport costs ever since subsidy removal.",
        "Tinubu promised jobs; inflation is destroying whatever small gains there were.",
        "Higher fuel prices = higher everything else. Valentines: food, transport, basic goods gone up.",
        "No repairs for decades, but the subsidy removal didn’t fix anything tangible in towns and villages.",
        "Security is worse, prices are worse. What exactly did we gain from removing fuel subsidy?",
        "They claim savings but the poor are paying the price — long queues, long walks, long suffering.",
        "Tinubu’s government says fuel subsidy was unsustainable; Nigerians feel abandoned.",
        "I support reform, but not at this speed and with zero protection for the vulnerable.",
        "Schools closing early because parents can’t afford transport for children.",
        "Never thought petrol would be a luxury in Nigeria — that’s the real cost of subsidy removal.",
        "Even prayers seem expensive now: fuel for generators, transport to church, costs mounting.",
        "The burden of subsidy removal falls on the many, but benefits go to the few with political connections.",
        "Government’s silence on citizen hardship is tragic — people starving, no relief, only policies.",
        "Tinubu says fuel subsidy removal helps the economy — yet daily life for many is getting worse.",
        "They removed subsidies — now people can’t even fill a jerrycan; everything else costs double.",
        "The poor are forced to choose: pay for food or fuel — no middle option anymore.",
        "’Economic discipline’ they call it… I call it law of the strong eating the weak.",
        "Tinubu must deliver quickly; otherwise, future promises won’t matter to people suffering today.",
        "Subsidy removal without clear public engagement is just top-down suffering.",
        "We tolerated corruption, but we expected compassion — not complete disregard."
    ]
    
    # Neutral comments
    neutral_comments = [
        "A balanced view: Tinubu has made some progress but challenges remain",
        "The 2027 elections will be crucial for Nigeria's future direction",
        "Whether Tinubu runs again will depend on his health and party support",
        "Tinubu has both supporters and critics. The debate continues.",
        "The president's performance has been mixed, with some successes and failures",
        "It's too early to judge Tinubu's presidency. We need more time.",
        "The opposition needs to present a strong candidate to challenge Tinubu in 2027",
        "Tinubu's chances in 2027 will depend on the economy's performance",
        "Nigerians are divided on Tinubu's performance as president",
        "The media should provide balanced coverage of Tinubu's achievements and failures",
        "We need to wait for more data before assessing Tinubu's presidency",
        "Tinubu's re-election bid will be a major topic in Nigerian politics",
        "The president has two more years to prove himself to Nigerians",
        "Different regions of Nigeria have different opinions about Tinubu",
        "Young Nigerians have mixed feelings about Tinubu's leadership",
        "Tinubu's political machine is strong, but opposition is growing",
        "The international community is watching Tinubu's presidency closely",
        "Economic indicators will determine Tinubu's popularity in 2027",
        "Tinubu's ability to manage Nigeria's diversity will be tested",
        "The president's policy decisions will shape his re-election chances",
        "We should consider multiple perspectives when evaluating Tinubu's presidency",
        "Tinubu's age and health will be factors in the 2027 election",
        "The ruling party's performance will affect Tinubu's re-election bid",
        "Nigerians will weigh Tinubu's accomplishments against his failures",
        "The 2027 election will be a referendum on Tinubu's first term",
        "Tinubu's legacy will be determined by his handling of key national issues",
        "The president's second term bid faces both opportunities and challenges",
        "Public opinion on Tinubu's performance varies across demographic groups",
        "Tinubu's economic policies will be closely scrutinized in the lead-up to 2027",
        "The president's relationship with state governors will influence his re-election",
        "Tinubu's international engagements affect how Nigerians perceive his leadership",
        "The administration's response to economic challenges will shape voter opinions",
        "Tinubu's ability to deliver on campaign promises will impact his popularity",
        "The president's approach to security issues will be a key factor in 2027",
        "Tinubu's handling of corruption cases will influence public trust",
        "The administration's social programs will affect different regions differently",
        "Tinubu's infrastructure projects will have varying impacts across the country",
        "The president's educational reforms will take time to show results",
        "Tinubu's healthcare initiatives face implementation challenges",
        "The administration's agricultural policies have both supporters and critics",
        "Tinubu's digital transformation agenda is still in early stages",
        "The president's environmental policies balance development and conservation",
        "Tinubu's foreign policy approach reflects changing global dynamics",
        "The administration's response to climate change is evolving",
        "Tinubu's cultural policies aim to promote Nigeria's diverse heritage",
        "The president's sports development initiatives have both successes and limitations",
        "Tinubu's youth engagement strategies are being tested",
        "The administration's women empowerment programs face societal challenges",
        "Tinubu's approach to traditional institutions respects cultural diversity",
        "The president's interfaith initiatives promote religious tolerance",
         "The president announced a policy on agriculture; we’ll see how it is implemented.",
        "There was a meeting today between government and labor unions about fuel prices.",
        "Some Nigerians support the subsidy removal, others oppose it — the debate continues.",
        "The administration released a statement on inflation but no clear plan yet.",
        "Government says repairs to roads will start next quarter.",
        "Many Nigerians are waiting for more transparency on how funds are being used.",
        "A new road was opened; locals are watching to see if maintenance holds.",
        "Officials introduced a health initiative; time will tell its impact.",
        "The president met foreign investors; promises were made but execution is yet unknown.",
        "Citizens await details of the new policy on education reform.",
        "There has been notice of more budget allocations to social services this year.",
        "Some regions report improvements in water supply; others still struggle.",
        "Authorities say power supply will improve gradually.",
        "Government proposed revision of tax structures — mixed reactions so far.",
        "The administration claims job creation is a priority.",
        "A task force was established to look into subsidy and inflation concerns.",
        "The president’s speech addressed hardship but also optimism.",
        "There are plans to extend cash transfer programs.",
        "Transparency initiatives were launched; monitoring needed.",
        "Officials are negotiating with foreign partners for infrastructure funding.",
        "Some citizens are hopeful about policies, others remain skeptical.",
        "The administration published a schedule of projects for rural development.",
        "We’re seeing increased dialogue between government and civil society.",
        "Some taxes were reduced in certain sectors; effect not yet visible.",
        "Government says it will target the vulnerable with relief programs.",
        "There was media coverage of protests, but also of proposed reforms.",
        "Officials indicated that inflation might slow in coming months.",
        "Some power outages have reduced, but many still complain about inconsistency.",
        "Reports suggest that agriculture subsidy might be restored for some farmers.",
        "Veterans and retirees commented on pension reforms with guarded optimism.",
        "Local businesses report mixed experiences under current economic policies.",
        "There was a roundtable discussion on youth unemployment.",
        "Government data on prices released today shows some decline in staple goods.",
        "Police reforms were promised in a recent policy address.",
        "Citizens are being surveyed about recent economic changes.",
        "There is acknowledgement from government about past failures.",
        "Public works like drainage projects are underway in some communities.",
        "There was an official apology for service failures in health sector.",
        "Some Nigerians praise efforts to improve digital infrastructure.",
        "The president’s plan for renewable energy was presented.",
        "Officials shut down a corrupt scheme — small win, but appreciated.",
        "Some regulatory reforms have been passed into law.",
        "The government’s budget was revised to include social welfare.",
        "Community meetings held to discuss local infrastructure needs.",
        "There are reports of improved internet access in rural areas.",
        "The president’s speech included recognition of citizen hardships.",
        "Some sectors (e.g. telecoms) report moderate growth under current policies.",
        "Observers note that anti-corruption agencies are more active lately."
    ]
    
    # Generate 250 data points
    data = {
        'platform': [],
        'username': [],
        'content': [],
        'date': [],
        'likes': []
    }
    
    # Generate dates
    start_date = datetime.date(2023, 10, 1)
    end_date = datetime.date(2023, 12, 31)
    date_range = [start_date + datetime.timedelta(days=x) for x in range((end_date - start_date).days + 1)]
    
    for i in range(250):
        # Randomly select platform and user
        data['platform'].append(np.random.choice(platforms))
        data['username'].append(np.random.choice(users))
        
        # Randomly select comment type (40% positive, 40% negative, 20% neutral)
        comment_type = np.random.choice(['positive', 'negative', 'neutral'], p=[0.4, 0.4, 0.2])
        
        if comment_type == 'positive':
            data['content'].append(np.random.choice(positive_comments))
        elif comment_type == 'negative':
            data['content'].append(np.random.choice(negative_comments))
        else:
            data['content'].append(np.random.choice(neutral_comments))
        
        # Random date and likes
        random_date = np.random.choice(date_range)
        data['date'].append(random_date.strftime('%Y-%m-%d'))
        data['likes'].append(np.random.randint(5, 500))
    
    df = pd.DataFrame(data)
    df.to_csv('social_media_data.csv', index=False)
    print("Sample data with 250 entries created: 'social_media_data.csv'")
    return df

def main():
    """Main function to run the sentiment analysis"""
    analyzer = SocialMediaSentimentAnalyzer()
    
    # Create sample data (you can replace this with loading your own CSV)
    create_sample_data()
    
    # Load the data
    analyzer.load_data('social_media_data.csv')
    
    # Process the data
    analyzer.process_data()
    
    # Generate and display report
    analyzer.generate_report()
    
    # Save results
    analyzer.save_results('social_media_sentiment_analysis_results.csv')
    
    print("\nAnalysis complete! Check the generated visualizations and CSV file for results.")

if __name__ == "__main__":
    main()