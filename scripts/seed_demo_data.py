"""Seed the database with realistic demo news articles to demonstrate the full pipeline."""

import sys
sys.path.insert(0, "src")

from datetime import datetime, timedelta, date
from news_scenarios.core.models import Article, NewsCategory
from news_scenarios.core.database import Database
from news_scenarios.core.vector_store import VectorStore
from news_scenarios.analysis.embeddings import EmbeddingEngine

# Realistic news articles spanning multiple topics
DEMO_ARTICLES = [
    # --- Cluster 1: Middle East Oil / Energy tensions ---
    Article(title="Oil prices surge as Middle East tensions escalate following naval confrontation",
            content="Oil prices jumped more than 4% on Tuesday as tensions in the Middle East intensified following a naval confrontation in the Strait of Hormuz. Brent crude rose to $92 per barrel, its highest level in three months. The incident involved Iranian naval vessels and a commercial tanker, raising fears of disruption to one of the world's most critical oil shipping routes. Approximately 20% of global oil supply passes through the strait daily.",
            summary="Oil prices jumped 4% after naval confrontation in Strait of Hormuz raised fears of supply disruption",
            url="https://news.example.com/oil-prices-surge-1", source="demo", source_name="Demo News",
            category=NewsCategory.INTERNATIONAL, published_at=datetime(2026, 2, 28, 8, 0)),
    Article(title="OPEC+ emergency meeting called as Gulf tensions threaten oil supply routes",
            content="OPEC+ has called an emergency meeting following escalating tensions in the Persian Gulf that threaten to disrupt global oil supply chains. Saudi Arabia's energy minister warned that any closure of the Strait of Hormuz would be catastrophic for global energy markets. The cartel is considering increasing output quotas to offset potential supply shortfalls. Meanwhile, the US has deployed additional naval assets to the region.",
            summary="OPEC+ calls emergency meeting over Gulf tensions threatening global oil supply",
            url="https://news.example.com/opec-emergency-2", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 28, 9, 0)),
    Article(title="Energy companies scramble as shipping insurers raise premiums for Gulf routes",
            content="Major shipping insurance companies have dramatically increased premiums for vessels transiting the Persian Gulf, adding further pressure to an already strained global energy supply chain. Lloyd's of London syndicates have raised war risk premiums by up to 300%. Several major tanker companies including Euronav and Frontline have reportedly diverted vessels away from the region, opting for the longer Cape of Good Hope route.",
            summary="Shipping insurance premiums soar 300% for Gulf routes as energy supply chains face disruption",
            url="https://news.example.com/shipping-insurance-3", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 27, 14, 0)),
    Article(title="Iran warns of retaliation as Western navies increase presence in Hormuz strait",
            content="Iran's foreign ministry has issued a stern warning against what it calls provocative military build-up by Western nations near its territorial waters. The statement comes as the UK Royal Navy and French naval forces join the US in bolstering their presence in the region. Diplomatic channels remain open but progress is slow, according to EU foreign policy chief.",
            summary="Iran warns against Western military build-up near Strait of Hormuz as diplomatic tensions rise",
            url="https://news.example.com/iran-warns-4", source="demo", source_name="Demo News",
            category=NewsCategory.INTERNATIONAL, published_at=datetime(2026, 2, 27, 10, 0)),
    Article(title="Global fuel prices at the pump hit six-month high amid Gulf crisis fears",
            content="Petrol prices across Europe and the United States have reached their highest levels in six months as the crisis in the Persian Gulf continues to spook energy markets. In the UK, the average price of unleaded petrol rose to 152p per litre. Consumer groups warn that prolonged disruption could push prices above the records set during the 2022 energy crisis.",
            summary="Petrol prices hit six-month highs across Europe and US as Gulf crisis escalates",
            url="https://news.example.com/fuel-prices-5", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 26, 16, 0)),
    Article(title="Natural gas prices spike as LNG tankers reroute away from Gulf shipping lanes",
            content="Natural gas prices in Europe surged 8% as LNG carriers began avoiding the Persian Gulf, the world's largest LNG exporting region. Qatar, the world's top LNG exporter, said shipments would continue but acknowledged increased risks. European gas storage levels are at 45%, below the five-year average, raising concerns about energy security heading into the final weeks of winter.",
            summary="European gas prices surge 8% as LNG tankers avoid Gulf routes; storage levels below average",
            url="https://news.example.com/gas-spike-6", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 26, 11, 0)),

    # --- Cluster 2: UK Political / Budget & Tax ---
    Article(title="UK Chancellor announces emergency budget measures to boost growth",
            content="The UK Chancellor has unveiled a package of emergency budget measures aimed at stimulating economic growth, including a temporary reduction in business rates for high street retailers, a new investment allowance for manufacturing, and an extension of the energy price guarantee. The measures are expected to cost £15 billion over two years. The opposition has criticised the package as too little too late.",
            summary="Chancellor unveils £15bn emergency budget package including business rate cuts and investment allowances",
            url="https://news.example.com/uk-budget-7", source="demo", source_name="Demo News",
            category=NewsCategory.UK_POLITICS, published_at=datetime(2026, 2, 28, 7, 0)),
    Article(title="Bank of England holds rates but signals possible cut amid growth concerns",
            content="The Bank of England's Monetary Policy Committee voted 6-3 to hold interest rates at 4.25%, but signalled that a cut could come as early as May if inflation continues to fall. Governor Andrew Bailey said the economic outlook had deteriorated since the last meeting, with GDP growth revised down to 0.8% for 2026. The pound fell 0.5% against the dollar following the announcement.",
            summary="Bank of England holds rates at 4.25% but signals possible May cut as GDP forecast drops to 0.8%",
            url="https://news.example.com/boe-rates-8", source="demo", source_name="Demo News",
            category=NewsCategory.UK_POLITICS, published_at=datetime(2026, 2, 27, 12, 0)),
    Article(title="UK business confidence falls to 18-month low amid regulatory uncertainty",
            content="A survey by the CBI shows UK business confidence has fallen to its lowest level in 18 months, driven by uncertainty over new environmental regulations, the national insurance increase, and the impact of global trade tensions. Small and medium-sized enterprises are particularly concerned about the cumulative cost burden. The survey of 750 firms found that 62% plan to reduce investment this year.",
            summary="CBI survey shows UK business confidence at 18-month low; 62% of firms plan to cut investment",
            url="https://news.example.com/uk-confidence-9", source="demo", source_name="Demo News",
            category=NewsCategory.UK_POLITICS, published_at=datetime(2026, 2, 27, 9, 0)),
    Article(title="Labour faces backbench rebellion over proposed green levy on manufacturers",
            content="The Prime Minister faces a growing backbench rebellion over plans to introduce a green levy on manufacturers, with at least 35 Labour MPs reportedly prepared to vote against the measure. Critics argue the levy will make UK manufacturers less competitive against overseas rivals, particularly in steel and automotive sectors. Industry groups have warned the levy could cost 50,000 jobs.",
            summary="35+ Labour MPs threaten rebellion over green manufacturing levy that could cost 50,000 jobs",
            url="https://news.example.com/labour-rebellion-10", source="demo", source_name="Demo News",
            category=NewsCategory.UK_POLITICS, published_at=datetime(2026, 2, 26, 15, 0)),
    Article(title="UK retail sales unexpectedly fall as consumers tighten belts",
            content="UK retail sales fell 1.2% in February, defying expectations of a 0.3% rise, as higher energy bills and mortgage costs continued to squeeze household budgets. Online sales were the worst hit, declining 2.8%. Food retailers reported flat sales while clothing and household goods saw the sharpest drops. Analysts warned the consumer spending outlook remains fragile.",
            summary="UK retail sales drop 1.2% in February as energy bills and mortgage costs squeeze consumers",
            url="https://news.example.com/retail-sales-11", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 25, 10, 0)),

    # --- Cluster 3: US-China Trade / Tech ---
    Article(title="US announces new semiconductor export restrictions targeting Chinese AI firms",
            content="The US Commerce Department has announced expanded export controls on advanced semiconductors and chip-making equipment to China, specifically targeting companies developing AI systems. The new rules restrict sales of chips with processing capabilities above certain thresholds and extend controls to third-party nations that might serve as intermediaries. China's Ministry of Commerce called the move a serious violation of international trade rules.",
            summary="US expands semiconductor export controls targeting Chinese AI firms; China condemns the move",
            url="https://news.example.com/us-chips-12", source="demo", source_name="Demo News",
            category=NewsCategory.INTERNATIONAL, published_at=datetime(2026, 2, 28, 6, 0)),
    Article(title="China retaliates with rare earth export controls affecting Western tech supply chains",
            content="China has announced restrictions on exports of gallium, germanium, and several other rare earth elements critical to semiconductor manufacturing, electric vehicle batteries, and defence systems. The move is seen as a direct response to US chip export controls. European manufacturers have expressed alarm, with several German automotive firms warning of potential production disruptions within weeks.",
            summary="China restricts rare earth exports affecting semiconductor and EV battery supply chains",
            url="https://news.example.com/china-rare-earth-13", source="demo", source_name="Demo News",
            category=NewsCategory.INTERNATIONAL, published_at=datetime(2026, 2, 27, 15, 0)),
    Article(title="NVIDIA shares fall 8% on fears of lost China revenue from new export rules",
            content="NVIDIA Corporation saw its shares fall 8% in pre-market trading following the announcement of expanded US semiconductor export controls. Analysts estimate the restrictions could cost NVIDIA up to $12 billion in annual revenue from Chinese customers. Other chip makers including AMD and Intel also saw significant declines. The Philadelphia Semiconductor Index fell 5.2%.",
            summary="NVIDIA drops 8% as new export rules threaten $12bn in annual China revenue; chip index falls 5.2%",
            url="https://news.example.com/nvidia-drop-14", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 28, 10, 0)),
    Article(title="European chipmakers scramble to assess impact of US-China tech war escalation",
            content="European semiconductor companies including ASML, Infineon, and STMicroelectronics are urgently assessing the impact of the latest US-China trade escalation. ASML, which produces the world's most advanced chip-making equipment, faces particular scrutiny as its machines are critical to the global semiconductor supply chain. The Dutch government is under pressure from both Washington and Beijing over export licence decisions.",
            summary="European chipmakers ASML, Infineon assess fallout from US-China semiconductor trade war escalation",
            url="https://news.example.com/eu-chips-15", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 27, 11, 0)),
    Article(title="Taiwan Semiconductor boosts US factory investment amid geopolitical concerns",
            content="TSMC has announced an additional $20 billion investment in its Arizona manufacturing facilities, bringing its total US commitment to $65 billion. The expansion is seen as a hedge against rising geopolitical risks in the Taiwan Strait. The new facility will produce 2nm chips by 2028. The announcement was welcomed by the Biden administration as a boost to US chip manufacturing independence.",
            summary="TSMC adds $20bn to Arizona investment, total now $65bn, as Taiwan Strait risks mount",
            url="https://news.example.com/tsmc-invest-16", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 26, 9, 0)),

    # --- Cluster 4: Climate / Extreme Weather ---
    Article(title="Record floods across Southeast Asia disrupt global supply chains",
            content="Catastrophic flooding across Thailand, Vietnam, and Malaysia has forced the closure of hundreds of factories and disrupted major shipping routes. The floods, described as the worst in 50 years, have particularly affected electronics manufacturing hubs in Thailand and rubber plantations in Malaysia. Global supply chain experts warn of ripple effects that could last months, particularly for automotive and consumer electronics sectors.",
            summary="Worst-in-50-years flooding across SE Asia closes hundreds of factories, disrupts shipping routes",
            url="https://news.example.com/asia-floods-17", source="demo", source_name="Demo News",
            category=NewsCategory.INTERNATIONAL, published_at=datetime(2026, 2, 28, 5, 0)),
    Article(title="Thai automotive suppliers halt production as floodwaters inundate industrial parks",
            content="Major automotive component suppliers in Thailand's Eastern Seaboard industrial zone have halted production after floodwaters breached flood defences. Companies including Denso, Toyota's parts division, and several tier-2 suppliers have suspended operations. Toyota and Honda have warned of potential production delays at their global assembly plants. The disruption echoes the devastating 2011 Thai floods that caused $46 billion in damage.",
            summary="Thai automotive suppliers halt production as floods breach industrial zone defences; Toyota, Honda warn of delays",
            url="https://news.example.com/thai-auto-18", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 27, 8, 0)),
    Article(title="Global reinsurers warn of record catastrophe losses from 2026 extreme weather",
            content="Munich Re and Swiss Re have warned that 2026 is on track to set a new record for insured catastrophe losses, with the Southeast Asian floods alone expected to cost insurers $15-20 billion. Combined with the California wildfire season and Hurricane Beatrice, total insured losses for 2026 could exceed $150 billion. The companies warned of further premium increases across all lines of property insurance.",
            summary="Munich Re, Swiss Re warn 2026 insured catastrophe losses could exceed $150bn record",
            url="https://news.example.com/reinsurance-19", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 26, 14, 0)),
    Article(title="UN climate chief calls for emergency adaptation funding after Asia disaster",
            content="The UN's climate change secretary has called for an emergency mobilisation of adaptation funding following the devastating floods in Southeast Asia. The call comes ahead of the next COP summit and has intensified pressure on developed nations to deliver on their $100 billion annual climate finance pledge. Several developing nations have accused rich countries of failing to act on climate commitments.",
            summary="UN calls for emergency climate adaptation funding after SE Asia floods ahead of COP summit",
            url="https://news.example.com/un-climate-20", source="demo", source_name="Demo News",
            category=NewsCategory.INTERNATIONAL, published_at=datetime(2026, 2, 26, 12, 0)),
    Article(title="Malaysian rubber exports plunge as plantations submerged by flooding",
            content="Malaysia's rubber exports have fallen 40% following severe flooding that has submerged vast plantation areas in Johor and Pahang states. Natural rubber prices have surged to a five-year high on commodity markets. The disruption is expected to affect global tyre manufacturing, medical glove production, and industrial rubber goods for several months. Thailand's rubber production has also been significantly impacted.",
            summary="Malaysian rubber exports down 40% from floods; prices hit 5-year high affecting tyre and medical sectors",
            url="https://news.example.com/rubber-21", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 25, 8, 0)),

    # --- Cluster 5: Defence / NATO spending ---
    Article(title="NATO members agree to raise defence spending target to 3% of GDP",
            content="NATO leaders have agreed in principle to raise the alliance's defence spending target from 2% to 3% of GDP, with a 2030 deadline for compliance. The decision follows mounting concerns over Russian military modernisation and the conflict in Ukraine. The UK and France have pledged immediate increases, while Germany faces domestic political challenges in meeting the new target. Defence industry shares surged across European markets.",
            summary="NATO agrees 3% GDP defence spending target by 2030; UK and France pledge immediate increases",
            url="https://news.example.com/nato-spending-22", source="demo", source_name="Demo News",
            category=NewsCategory.INTERNATIONAL, published_at=datetime(2026, 2, 28, 11, 0)),
    Article(title="BAE Systems wins £8bn contract as UK accelerates defence procurement",
            content="BAE Systems has been awarded an £8 billion contract to build the next generation of armoured vehicles for the British Army, the largest UK defence contract in a decade. The deal will create 4,000 jobs across facilities in Northern England and Scotland. The contract is part of a broader acceleration of UK defence procurement following the NATO spending commitment.",
            summary="BAE Systems wins £8bn armoured vehicle contract, largest UK defence deal in a decade, creating 4,000 jobs",
            url="https://news.example.com/bae-contract-23", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 27, 13, 0)),
    Article(title="European defence stocks rally on NATO spending commitment",
            content="European defence stocks rallied sharply following the NATO spending agreement, with the sector posting its best weekly gain in two years. BAE Systems rose 12%, Rheinmetall gained 15%, and Leonardo added 9%. Analysts upgraded earnings estimates across the sector, with Goldman Sachs estimating the new 3% target could generate $300 billion in additional defence spending across NATO members over the next five years.",
            summary="Defence stocks surge: BAE +12%, Rheinmetall +15% on NATO 3% spending pledge worth estimated $300bn",
            url="https://news.example.com/defence-stocks-24", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 27, 16, 0)),
    Article(title="Rolls-Royce submarine division benefits from surge in naval defence orders",
            content="Rolls-Royce's submarine and naval division has seen a 45% increase in order backlog following new defence commitments from NATO allies. The company's nuclear submarine reactor business is particularly well-positioned as several NATO nations accelerate their naval programmes. Australia's AUKUS submarine programme and the UK's Dreadnought-class programme provide long-term revenue visibility.",
            summary="Rolls-Royce naval division sees 45% order backlog increase from NATO defence spending surge",
            url="https://news.example.com/rolls-royce-25", source="demo", source_name="Demo News",
            category=NewsCategory.BUSINESS, published_at=datetime(2026, 2, 26, 10, 0)),
]


def main():
    print("Seeding demo data...")
    db = Database("data/news.db")
    vs = VectorStore("data/chromadb")
    engine = EmbeddingEngine(model_name="all-MiniLM-L6-v2")

    new_count = 0
    articles_to_embed = []

    for article in DEMO_ARTICLES:
        article.expires_at = article.published_at + timedelta(days=30)
        if db.insert_article(article):
            articles_to_embed.append(article)
            new_count += 1

    print(f"Inserted {new_count} new articles ({len(DEMO_ARTICLES) - new_count} duplicates skipped)")

    if articles_to_embed:
        print("Generating embeddings...")
        texts = [f"{a.title}. {a.summary or ''}" for a in articles_to_embed]
        embeddings = engine.embed_batch(texts)

        ids = [a.id for a in articles_to_embed]
        metadatas = [
            {"source": a.source, "category": a.category.value, "published_at": a.published_at.isoformat()}
            for a in articles_to_embed
        ]
        vs.add_article_embeddings_batch(ids, embeddings, metadatas)

        for article in articles_to_embed:
            db.update_article_embedding(article.id, article.id)

        print(f"Generated and stored {len(embeddings)} embeddings")

    print(f"\nDatabase now has {db.get_article_count()} active articles")
    print(f"Vector store has {vs.article_count()} embeddings")
    db.close()
    print("Done!")


if __name__ == "__main__":
    main()
