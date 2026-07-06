"""
evaluate_ragas.py  –  RAGAS Evaluation for Nepal Legal RAG
===========================================================
Evaluates your RAG pipeline using the RAGAS framework:
  • Faithfulness        — hallucination check
  • Answer Relevancy    — does answer address the question?
  • Context Precision   — are retrieved chunks actually needed?
  • Context Recall      — are all relevant chunks retrieved?

Setup:
    pip install ragas datasets openai

Your Ollama (Gemma2:9b) is used as the LLM judge.
Your S-BERT model is used for embeddings inside RAGAS too.

Run:
    python evaluate_ragas.py --domain traffic
    python evaluate_ragas.py --domain citizenship
    python evaluate_ragas.py --domain all        ← default
    python evaluate_ragas.py --domain all --n 10 ← quick test with 10 questions
"""

import os
import json
import argparse
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────
#  GROUND TRUTH  (25 traffic + 25 citizenship)
#  reference  = ground truth answer  (used for context_recall)
#  Each question maps to real दफा numbers from the actual txt files
# ─────────────────────────────────────────────────────────────────────

GROUND_TRUTH = [

    # ════ TRAFFIC ════

    {"id":"T01","domain":"traffic",
     "question":"हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना हुन्छ?",
     "reference":"हेल्मेट नलगाई सवारी चलाएमा पहिलो पटक पाँच सय रुपैयाँ, दोस्रो पटक एक हजार रुपैयाँ र तेस्रो पटक वा सो भन्दा बढी पटक एक हजार पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ। यो दफा १६४(ढ) अन्तर्गत पर्छ।"},

    {"id":"T02","domain":"traffic",
     "question":"सुरक्षापेटी नबाँधी गाडी चलाएमा कति जरिवाना?",
     "reference":"सुरक्षापेटी नबाँधी सवारी चलाएमा दफा १६४(ढ) अन्तर्गत पहिलो पटक पाँच सय रुपैयाँ जरिवाना हुन्छ। दोस्रो पटक एक हजार र तेस्रो पटक वा सो भन्दा बढी एक हजार पाँच सय रुपैयाँ हुन्छ।"},

    {"id":"T03","domain":"traffic",
     "question":"लाइसेन्स नभई गाडी चलाएमा के हुन्छ?",
     "reference":"चालक अनुमतिपत्र साथमा नराखी सवारी चलाएमा दफा १६४(न) अन्तर्गत तत्काल जरिवाना हुन्छ। पहिलो पटक पाँच सय, दोस्रो पटक एक हजार रुपैयाँ जरिवाना हुन्छ।"},

    {"id":"T04","domain":"traffic",
     "question":"मातेर गाडी चलाएमा कति जरिवाना र सजाय?",
     "reference":"मादक पदार्थ सेवन गरी सवारी चलाएमा दफा १६४(झ) अन्तर्गत पहिलो पटक पाँच सय रुपैयाँ, दोस्रो पटक एक हजार, तेस्रो पटक एक हजार पाँच सय रुपैयाँ तत्काल जरिवाना गर्न सकिन्छ।"},

    {"id":"T05","domain":"traffic",
     "question":"ट्राफिक सिग्नल तोडेमा कति जरिवाना?",
     "reference":"ट्राफिक सङ्केत वा ईशारा उल्लङ्घन गरी सवारी चलाएमा दफा १६४(क) अन्तर्गत पहिलो पटक पाँच सय रुपैयाँ, दोस्रो पटक एक हजार, तेस्रो पटक एक हजार पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।"},

    {"id":"T06","domain":"traffic",
     "question":"लाइसेन्स बनाउन कति उमेर चाहिन्छ?",
     "reference":"दफा ४७ अनुसार ठूलो सवारीको निमित्त २१ वर्ष, मझौला र सानो सवारीको निमित्त अठार वर्ष उमेर पुगेको हुनुपर्छ। तर मोटरसाइकल र त्यस्तै दुईपाङ्ग्रे सवारीको निमित्त सोह्र वर्ष उमेर पुगेकाले चालक अनुमतिपत्र पाउन सक्छन्।"},

    {"id":"T07","domain":"traffic",
     "question":"चालक अनुमतिपत्र कसरी बनाउने?",
     "reference":"दफा ४८ अनुसार तोकिएको ढाँचामा अधिकार प्राप्त अधिकारी समक्ष दरखास्त दिनुपर्छ। दफा ४९ अनुसार परीक्षा लिइन्छ — सवारी चलाउन समर्थ छ छैन र ट्राफिक सङ्केत सम्बन्धी सामान्य ज्ञान जाँच गरिन्छ। परीक्षामा सफल भएपछि मात्र चालक अनुमतिपत्र दिइन्छ।"},

    {"id":"T08","domain":"traffic",
     "question":"ब्लुबुक हराएमा के गर्ने?",
     "reference":"दफा ४३ अनुसार दर्ताको प्रमाणपत्र (ब्लुबुक) हराएमा, च्यातिएमा, झुत्रो भई नबुझिने भएमा सो भएको मितिले पन्ध्र दिनभित्र सवारी धनीले अधिकार प्राप्त अधिकारी समक्ष तोकिएको ढाँचामा तोकिएको दस्तुर संलग्न राखी दरखास्त दिनुपर्छ।"},

    {"id":"T09","domain":"traffic",
     "question":"सवारी दुर्घटनामा ज्यान गएमा के सजाय?",
     "reference":"सवारी दुर्घटनामा ज्यान गएमा दफा १६० अन्तर्गत कैद र जरिवाना दुवै सजाय हुन सक्छ। दफा १५८ अनुसार यातायात निरीक्षकले अनुसन्धान गर्छन्।"},

    {"id":"T10","domain":"traffic",
     "question":"सवारी बीमा गराउनु अनिवार्य छ कि?",
     "reference":"दफा १५२ अनुसार तेस्रो पक्षको बीमा अनिवार्य छ। सवारी धनी वा व्यवस्थापकले तोकिएको रकमको तेस्रो पक्षको बीमा गराउनु पर्छ। दफा १५० अनुसार यात्रीको बीमा र दफा १४९ अनुसार चालकको बीमा पनि अनिवार्य छ।"},

    {"id":"T11","domain":"traffic",
     "question":"मोबाइल फोन प्रयोग गरी गाडी चलाउन पाइन्छ?",
     "reference":"सवारी चलाउँदा मोबाइल फोन प्रयोग गर्न दफा १६४ अन्तर्गत निषेध गरिएको छ र जरिवाना हुन्छ। लापरवाही साथ सवारी चलाएको कसुरमा तत्काल सजाय हुन्छ।"},

    {"id":"T12","domain":"traffic",
     "question":"निर्धारित गतिभन्दा बढी गतिमा गाडी चलाएमा के हुन्छ?",
     "reference":"निर्धारित गतिभन्दा बढी गतिमा सवारी चलाएमा दफा १६४(छ) अन्तर्गत पहिलो पटक पाँच सय रुपैयाँ, दोस्रो पटक एक हजार, तेस्रो पटक एक हजार पाँच सय रुपैयाँ तत्काल जरिवाना गरिन्छ।"},

    {"id":"T13","domain":"traffic",
     "question":"सवारी दर्ता गर्न कहाँ जाने?",
     "reference":"सवारी दर्ताका लागि दफा ३५ अनुसार सम्बन्धित यातायात कार्यालयमा अधिकार प्राप्त अधिकारी समक्ष तोकिएको ढाँचामा दरखास्त दिनुपर्छ।"},

    {"id":"T14","domain":"traffic",
     "question":"एकतर्फी सडकमा विपरीत दिशामा गाडी चलाएमा?",
     "reference":"एकतर्फी सडकमा विपरीत दिशामा सवारी चलाएमा दफा १६४(ङ) अन्तर्गत पहिलो पटक पाँच सय रुपैयाँ, दोस्रो पटक एक हजार रुपैयाँ तत्काल जरिवाना हुन्छ।"},

    {"id":"T15","domain":"traffic",
     "question":"दुर्घटना भएमा चालकले के गर्नुपर्छ?",
     "reference":"सवारी दुर्घटना भएमा चालकले घाइतेलाई नजिकको अस्पताल वा स्वास्थ्य केन्द्रमा उपचारको लागि लैजानु पर्छ र प्रहरीलाई तत्काल सूचना दिनुपर्छ।"},

    {"id":"T16","domain":"traffic",
     "question":"चालक अनुमतिपत्र निलम्बन कहिले हुन्छ?",
     "reference":"दफा ६० अनुसार ऐन वा नियम विपरीत चालकले पाँच पटकभन्दा बढी उल्लङ्घन गरेको प्रमाणित भएमा चालक अनुमतिपत्र छ महीनासम्मको लागि निलम्बन गर्न सकिन्छ।"},

    {"id":"T17","domain":"traffic",
     "question":"तोकिएभन्दा बढी यात्री राखेमा के जरिवाना?",
     "reference":"सवारीमा बस्ने मानिस वा मालसामानको हद निर्धारित गरिएकोमा सो हदभन्दा बढी राखी सवारी चलाएमा दफा १६४(ण) अन्तर्गत पहिलो पटक पाँच सय रुपैयाँ जरिवाना हुन्छ।"},

    {"id":"T18","domain":"traffic",
     "question":"सार्वजनिक सवारीमा बढी भाडा लिएमा के हुन्छ?",
     "reference":"निर्धारित भाडा दरभन्दा बढी भाडा लिई सवारी चलाएमा दफा १६४(थ) अन्तर्गत तत्काल जरिवाना हुन्छ। पहिलो पटक पाँच सय, दोस्रो पटक एक हजार रुपैयाँ जरिवाना गर्न सकिन्छ।"},

    {"id":"T19","domain":"traffic",
     "question":"नेपालमा सवारी कुन तर्फ चलाउने?",
     "reference":"नेपालमा सवारी बायाँ तर्फ चलाउनुपर्छ। सडकमा गलत साइड तर्फबाट सवारी चलाएमा दफा १६४(घ) अन्तर्गत जरिवाना हुन्छ।"},

    {"id":"T20","domain":"traffic",
     "question":"सवारीको वार्षिक जाँचपास गर्नुपर्छ?",
     "reference":"दफा ४१ अनुसार सवारीको प्राविधिक जाँचपास गराउनु अनिवार्य छ। दफा ९२ अनुसार म्याद नाघेपछि सात दिनभित्र पुनः जाँचपास गराउनुपर्छ। नगराएमा थप दस्तुर र जरिवाना हुन्छ।"},

    {"id":"T21","domain":"traffic",
     "question":"पार्किङ निषेध ठाउँमा गाडी राखेमा के हुन्छ?",
     "reference":"सवारी अड्याउन निषेध गरिएको ठाउँ वा समयमा सवारी अड्याएमा दफा १६४(ख) अन्तर्गत पहिलो पटक पाँच सय, दोस्रो पटक एक हजार रुपैयाँ तत्काल जरिवाना हुन्छ।"},

    {"id":"T22","domain":"traffic",
     "question":"राती बत्ती नबाली सवारी चलाएमा के हुन्छ?",
     "reference":"राती बत्ती नबाली सवारी चलाएमा दफा १६४(ज) अन्तर्गत पहिलो पटक पाँच सय, दोस्रो पटक एक हजार, तेस्रो पटक एक हजार पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।"},

    {"id":"T23","domain":"traffic",
     "question":"सवारीको नम्बर प्लेट नराखेमा के हुन्छ?",
     "reference":"नम्बर प्लेट नराखी सवारी चलाएमा दफा १६४(ठ) अन्तर्गत तत्काल जरिवाना हुन्छ। पहिलो पटक पाँच सय, दोस्रो पटक एक हजार रुपैयाँ जरिवाना हुन सक्छ।"},

    {"id":"T24","domain":"traffic",
     "question":"चार घण्टाभन्दा बढी यात्रामा के व्यवस्था छ?",
     "reference":"दफा १०३ अनुसार चार घण्टाभन्दा बढीको दूरीमा चल्ने यात्रीबाहक सार्वजनिक सवारीले प्रत्येक चार घण्टामा एकपटक आधाघण्टा विश्वाम गर्नु पर्छ।"},

    {"id":"T25","domain":"traffic",
     "question":"अवस्था ठीक नभएको सवारी चलाएमा के हुन्छ?",
     "reference":"अवस्था ठीक नभएको सवारी चलाएमा दफा १६४(च) अन्तर्गत पहिलो पटक पाँच सय, दोस्रो पटक एक हजार, तेस्रो पटक एक हजार पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।"},

    # ════ CITIZENSHIP ════

    {"id":"C01","domain":"citizenship",
     "question":"वंशजको नाताले नेपाली नागरिकता कसले पाउँछ?",
     "reference":"दफा ३(१) अनुसार जन्म हुँदा बाबु वा आमा नेपालको नागरिक भएमा त्यस्तो व्यक्ति वंशजको नाताले नेपालको नागरिक हुन्छ। दफा ३(५) अनुसार नेपाली नागरिक आमाबाट नेपालमा जन्म भई नेपालमै बसोबास गरेको तर बाबुको पहिचान नभएको व्यक्तिले पनि वंशजको आधारमा नागरिकता पाउँछ।"},

    {"id":"C02","domain":"citizenship",
     "question":"नागरिकता पाउन कति उमेर पुग्नुपर्छ?",
     "reference":"दफा ८(१) अनुसार वंशजको नाताले नेपाली नागरिकताको प्रमाणपत्र लिन चाहने सोह्र वर्ष उमेर पूरा भएको व्यक्तिले निवेदन दिन सक्छ। दफा २(क) मा नाबालक भन्नाले सोह्र वर्ष उमेर पूरा नभएको व्यक्ति भनिएको छ।"},

    {"id":"C03","domain":"citizenship",
     "question":"विदेशी नागरिकसँग विवाह गरेमा नागरिकता के हुन्छ?",
     "reference":"दफा ५(१) अनुसार नेपाली नागरिकसँग वैवाहिक सम्बन्ध भएकी विदेशी महिलाले नेपालको नागरिकता प्राप्त गर्न तोकिएको अधिकारी समक्ष निवेदन दिन सक्छिन्। दफा ५(२) अनुसार विदेशी नागरिकसँग विवाह गरेकी नेपाली नागरिक महिलाबाट जन्मिएका सन्तानले अङ्गीकृत नागरिकता पाउन सक्छन्।"},

    {"id":"C04","domain":"citizenship",
     "question":"दोहोरो नागरिकता पाइन्छ नेपालमा?",
     "reference":"दफा १३ अनुसार कसैले पनि एकभन्दा बढी नागरिकताको प्रमाणपत्र लिन हुँदैन। दफा १०(१) अनुसार नेपाली नागरिकले विदेशी मुलुकको नागरिकता प्राप्त गरेपछि नेपाली नागरिकता कायम रहँदैन।"},

    {"id":"C05","domain":"citizenship",
     "question":"बाबुको पहिचान नभएमा आमाबाट नागरिकता पाउन सकिन्छ?",
     "reference":"दफा ३(५) अनुसार नेपालको नागरिक आमाबाट नेपालमा जन्म भई नेपालमै बसोबास गरेको, तर बाबुको पहिचान नभएको व्यक्तिले वंशजको आधारमा नेपालको नागरिकता प्राप्त गर्न सक्छ। दफा ८(१)(क१) अनुसार निवेदन दिँदा बाबुको पहिचान हुन नसकेको स्वघोषणा संलग्न गर्नुपर्छ।"},

    {"id":"C06","domain":"citizenship",
     "question":"नागरिकता बनाउन कस्ता कागजात चाहिन्छन्?",
     "reference":"दफा ८(१) अनुसार बाबु वा आमा वा तीन पुस्ताभित्रको नातेदारको नेपाली नागरिकताको प्रमाणपत्र र जन्मस्थान र नाता खुल्ने गाउँपालिका वा नगरपालिकाको सिफारिस संलग्न गरी निवेदन दिनुपर्छ।"},

    {"id":"C07","domain":"citizenship",
     "question":"नागरिकता कहाँ बनाउने?",
     "reference":"दफा ९ अनुसार वंशजको नाताले वा अङ्गीकृत नेपाली नागरिकताको प्रमाणपत्र जारी गर्ने अधिकार तोकिएको अधिकारीलाई हुन्छ। दफा ८(१) अनुसार तोकिएको अधिकारी समक्ष निवेदन दिनुपर्छ।"},

    {"id":"C08","domain":"citizenship",
     "question":"पन्ध्र वर्ष नेपालमा बसेको विदेशीले नागरिकता पाउन सक्छ?",
     "reference":"दफा ५(४) अनुसार विज्ञान, कला, साहित्य, मानव कल्याण वा नेपालको विकासमा विशेष योगदान पुर्याएको व्यक्तिले कम्तीमा पन्ध्र वर्ष नेपालमा बसोबास गरेको, नेपाली भाषा जानेको, अन्य मुलुकको नागरिकता त्यागेको शर्तमा अङ्गीकृत नेपाली नागरिकता पाउन सक्छ।"},

    {"id":"C09","domain":"citizenship",
     "question":"नागरिकताको प्रमाणपत्र हराएमा के गर्ने?",
     "reference":"दफा १७ अनुसार नागरिकताको प्रमाणपत्रमा सानातिना त्रुटि भई सच्याउन वा दफा १३ अनुसार बसाइँ सरेको आधारमा अर्को प्रमाणपत्र लिन सम्बन्धित कार्यालयमा निवेदन दिनुपर्छ।"},

    {"id":"C10","domain":"citizenship",
     "question":"नेपाली नागरिकता कहिले गुम्छ?",
     "reference":"दफा १०(१) अनुसार नेपाली नागरिकले स्वेच्छाले विदेशी मुलुकको नागरिकता प्राप्त गरेपछि नेपाली नागरिकता कायम रहँदैन। दफा १०(२) अनुसार नागरिकता त्यागेको सूचना दर्ता भएको मितिदेखि नागरिकता कायम रहँदैन।"},

    {"id":"C11","domain":"citizenship",
     "question":"जन्म भएको देशले नागरिकता दिन्छ, नेपाली नागरिकतामा के हुन्छ?",
     "reference":"दफा १०(४) अनुसार कुनै व्यक्तिलाई एकै साथ नेपालको र विदेशी मुलुकको नागरिकता प्राप्त हुने अवस्था भएमा सोह्र वर्ष उमेर पुगेको दुई वर्षभित्र कुनै एक मुलुकको नागरिकता रोज्नुपर्छ। त्यसरी नरोजेमा नेपाली नागरिकता कायम रहँदैन।"},

    {"id":"C12","domain":"citizenship",
     "question":"गैर आवासीय नेपाली नागरिकता के हो?",
     "reference":"दफा ७क(१) अनुसार विदेशी मुलुकको नागरिकता प्राप्त गरी दक्षिण एसियाली क्षेत्रीय सहयोग सङ्गठनका सदस्य राष्ट्रबाहेकका देशमा बस्ने, साविकमा नेपाली नागरिक रहेका व्यक्ति वा उनका बाजे बज्यैले आर्थिक, सामाजिक तथा सांस्कृतिक अधिकारको उपभोग गर्न पाउने गरी गैर आवासीय नेपाली नागरिकता पाउन सक्छन्।"},

    {"id":"C13","domain":"citizenship",
     "question":"विवाहपछि महिलाले थर बदल्न नागरिकता सच्याउन के गर्ने?",
     "reference":"दफा १७(३) अनुसार विवाह वा सम्बन्ध विच्छेद भएकी महिलाले थर, वर्ण वा अन्य विवरण संशोधन गर्न निवेदन दिएमा तोकिएको अधिकारीले पहिले लिएको नागरिकताको प्रमाणपत्र खिची थर वा विवरण संशोधन गरी अर्को नागरिकताको प्रमाणपत्र दिन सक्छ।"},

    {"id":"C14","domain":"citizenship",
     "question":"झुट्ठो विवरण दिएर लिएको नागरिकता के हुन्छ?",
     "reference":"दफा १२ अनुसार झुट्ठो विवरण दिई नेपाली नागरिकताको प्रमाणपत्र लिएको प्रमाणित भएमा तोकिएको अधिकारीले त्यस्तो नागरिकताको प्रमाणपत्र रद्द गर्छ। दफा २१(१) अनुसार एक वर्षदेखि पाँच वर्षसम्म कैद वा पचास हजारदेखि एक लाख रुपैयाँसम्म जरिबाना वा दुवै सजाय हुन्छ।"},

    {"id":"C15","domain":"citizenship",
     "question":"विदेशमा जन्मेको बच्चाले नेपाली नागरिकता पाउँछ?",
     "reference":"दफा ३(१) अनुसार जन्म हुँदा बाबु वा आमा नेपालको नागरिक भएमा विदेशमा जन्मेको भए पनि वंशजको नाताले नेपाली नागरिकता पाउन सकिन्छ। दफा ३(६) अनुसार विदेशी नागरिकसँग विवाह गरेकी नेपाली महिलाबाट विदेशमा जन्मेको सन्तानको हकमा बाबु र आमा दुवै नेपाली नागरिक हुनुपर्ने शर्त छ।"},

    {"id":"C16","domain":"citizenship",
     "question":"अनाथ बच्चाले नागरिकता कसरी पाउँछ?",
     "reference":"दफा ८(१)(ग) अनुसार पितृत्व र मातृत्व ठेगान नभएको बच्चाले बालमन्दिर वा अनाथालय जस्ता मान्यताप्राप्त संस्थाको सिफारिस र सम्बन्धित स्थानीय तहको सिफारिसमा नागरिकता पाउन सक्छ। कानुनी संरक्षकद्वारा हुर्काइएको भए संरक्षकको सनाखत र नागरिकताको प्रमाणपत्र समेत चाहिन्छ।"},

    {"id":"C17","domain":"citizenship",
     "question":"अङ्गीकृत नागरिकतामा नेपाली भाषा जानुपर्छ?",
     "reference":"दफा ५(४)(क) अनुसार अङ्गीकृत नेपाली नागरिकता पाउन नेपाली वा नेपालमा प्रचलित अन्य कुनै भाषा बोल्न र लेख्न जानेको हुनुपर्छ।"},

    {"id":"C18","domain":"citizenship",
     "question":"एकल आमाबाट नागरिकता पाउन के गर्ने?",
     "reference":"दफा ३(५) अनुसार नेपाली नागरिक आमाबाट नेपालमा जन्म भई बसोबास गरेको तर बाबुको पहिचान नभएको व्यक्तिले वंशजको आधारमा नागरिकता पाउँछ। दफा ८(१)(क१) अनुसार बाबुको पहिचान हुन नसकेको व्यहोरा आफूले र आमाले गरेको स्वघोषणा संलग्न गर्नुपर्छ।"},

    {"id":"C19","domain":"citizenship",
     "question":"नागरिकतामा उमेर वा थर फरक परेमा के गर्ने?",
     "reference":"दफा १७(१) अनुसार नागरिकताको प्रमाणपत्रमा उल्लिखित थर वा उमेर शैक्षिक योग्यताको प्रमाणपत्रमा फरक परेमा वा सानातिना त्रुटि भएमा आवश्यक प्रमाण सहित तोकिएको अधिकारी समक्ष निवेदन दिनुपर्छ।"},

    {"id":"C20","domain":"citizenship",
     "question":"नागरिकता दिन अस्वीकार भएमा कहाँ उजुरी गर्ने?",
     "reference":"दफा १८(१) अनुसार कुनै अधिकारीले दिएको आदेशबाट नकान पर्ने व्यक्तिले त्यस्तो आदेश भएको मितिले पैंतीस दिनभित्र नेपाल सरकार समक्ष निवेदन गर्न सक्छ। दफा १४(२) अनुसार नागरिकताबाट हटाउने आदेशमा पैंतीस दिनभित्र उच्च अदालतमा पुनरावेदन लाग्न सक्छ।"},

    {"id":"C21","domain":"citizenship",
     "question":"मृत बाबुको नागरिकताबाट सन्तानले नागरिकता पाउँछ?",
     "reference":"दफा ३(१) अनुसार जन्म हुँदा बाबु नेपालको नागरिक भएमा वंशजको नाताले नागरिकता पाइन्छ। दफा ८(१)(क) अनुसार बाबु वा आमा वा तीन पुस्ताभित्रका नातेदारको नागरिकताको प्रमाणपत्र संलग्न गरी निवेदन दिन सकिन्छ।"},

    {"id":"C22","domain":"citizenship",
     "question":"नागरिकता त्यागेर फेरि नेपाल आएमा के हुन्छ?",
     "reference":"दफा ११ अनुसार विदेशी नागरिकता प्राप्त गरेपछि पुनः नेपालमा आई बसोबास गरेको र विदेशी मुलुकको नागरिकता त्यागेको निस्सा तोकिएको अधिकारीलाई दिएमा त्यस्तो निस्सा दर्ता भएको मितिदेखि नेपाली नागरिकता पुनः कायम हुन्छ।"},

    {"id":"C23","domain":"citizenship",
     "question":"किर्ते नागरिकताको प्रमाणपत्र बनाएमा के सजाय?",
     "reference":"दफा २१(३) अनुसार नेपाली नागरिकताको झुट्ठो वा किर्ते प्रमाणपत्र खडा गरेमा वा बनाई प्रचलनमा ल्याएमा एक वर्षदेखि पाँच वर्षसम्म कैद वा बीस हजारदेखि एक लाख रुपैयाँसम्म जरिबाना वा दुवै सजाय हुन्छ।"},

    {"id":"C24","domain":"citizenship",
     "question":"गैर आवासीय नेपाली नागरिकता लिन कस्ता कागजात चाहिन्छन्?",
     "reference":"दफा ७क(२) अनुसार निवेदक वा उनको बाजे बज्यैको साविकको नेपाली नागरिकताको प्रमाण, नागरिकता त्यागेको प्रमाण, विदेशी मुलुकको नागरिकता भएको प्रमाण, SAARC बाहेकको देशमा बसोबास गरेको प्रमाण र नेपालको संविधान पालना गर्ने प्रतिबद्धतापत्र संलग्न गर्नुपर्छ।"},

    {"id":"C25","domain":"citizenship",
     "question":"नागरिकताको प्रमाणपत्रमा लैङ्गिक पहिचान राख्न सकिन्छ?",
     "reference":"दफा ८क(३) अनुसार यस ऐन बमोजिम दिइने नेपाली नागरिकताको प्रमाणपत्रमा तोकिए बमोजिम लैङ्गिक पहिचान समेत खुलाउनुपर्छ।"},
]


# ─────────────────────────────────────────────────────────────────────
#  RAGAS DATASET BUILDER
# ─────────────────────────────────────────────────────────────────────

def build_ragas_dataset(domain_filter: str, n_questions: int):
    """
    Runs every question through your RAG pipeline, collects:
      - question
      - answer        (from Gemma2:9b)
      - contexts      (retrieved chunks — list of strings)
      - ground_truth  (reference answer)
    Returns a Hugging Face Dataset ready for RAGAS evaluate().
    """
    from datasets import Dataset
    from step5_rag_generate import generate_answer, get_embedder, get_client, load_dataset as rag_load

    # Warm up models
    get_embedder()
    get_client()
    for d in ("traffic", "citizenship"):
        rag_load(d)

    questions = GROUND_TRUTH
    if domain_filter != "all":
        questions = [q for q in questions if q["domain"] == domain_filter]
    if n_questions:
        questions = questions[:n_questions]

    print(f"\n{'='*65}")
    print(f"  Building RAGAS dataset — {len(questions)} questions")
    print(f"{'='*65}\n")

    rows = {
        "question":     [],
        "answer":       [],
        "contexts":     [],
        "ground_truth": [],
        "id":           [],
        "domain":       [],
    }

    for i, item in enumerate(questions, 1):
        print(f"  [{i:02d}/{len(questions)}] {item['id']}  {item['question'][:55]}…")

        try:
            answer, confidence, contexts, scores = generate_answer(
                item["question"], item["domain"]
            )
            # RAGAS expects contexts as list[str]
            ctx_texts = [c["text"] for c in contexts[:5]]
        except Exception as e:
            print(f"     ⚠ RAG error: {e}")
            answer    = ""
            ctx_texts = [""]

        rows["question"].append(item["question"])
        rows["answer"].append(answer)
        rows["contexts"].append(ctx_texts)
        rows["ground_truth"].append(item["reference"])
        rows["id"].append(item["id"])
        rows["domain"].append(item["domain"])

        print(f"     ✓ answer={len(answer)} chars, {len(ctx_texts)} contexts")

    return Dataset.from_dict(rows)


# ─────────────────────────────────────────────────────────────────────
#  RAGAS METRICS SETUP
#  We use Ollama (Gemma2:9b) as the LLM judge —
#  same model you already have running locally.
# ─────────────────────────────────────────────────────────────────────

def get_ragas_config():
    """
    Configure RAGAS to use:
      LLM  : Gemma2:9b via Ollama (localhost:11434)
      Embed: syubraj/sentence_similarity_nepali_v2 via HuggingFace
    """
    from langchain_openai import ChatOpenAI
    from langchain_openai import OpenAIEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_huggingface import HuggingFaceEmbeddings

    # ── LLM: Gemma2:9b via Ollama ──────────────────────────────────
    # Ollama exposes an OpenAI-compatible API at port 11434
    llm = ChatOpenAI(
        model        = "gemma2:9b",
        base_url     = "http://localhost:11434/v1",
        api_key      = "ollama",
        temperature  = 0.1,
        max_tokens   = 512,
        timeout      = 180,
        max_retries  = 2,
    )
    ragas_llm = LangchainLLMWrapper(llm)

    # ── Embeddings: Nepali SBERT ────────────────────────────────────
    hf_emb = HuggingFaceEmbeddings(
        model_name = "syubraj/sentence_similarity_nepali_v2",
        model_kwargs = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )
    ragas_emb = LangchainEmbeddingsWrapper(hf_emb)

    return ragas_llm, ragas_emb


# ─────────────────────────────────────────────────────────────────────
#  RUN RAGAS EVALUATION
# ─────────────────────────────────────────────────────────────────────

def run_ragas(domain_filter: str = "all", n_questions: int = 0, save: bool = False):
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )

    # ── Build dataset from your RAG pipeline ──────────────────────
    dataset = build_ragas_dataset(domain_filter, n_questions)

    # ── Configure LLM + Embeddings ────────────────────────────────
    print("\n  Configuring RAGAS with Gemma2:9b (Ollama) + Nepali SBERT…")
    ragas_llm, ragas_emb = get_ragas_config()

    # Inject your LLM and embedder into each metric
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for m in metrics:
        m.llm       = ragas_llm
        m.embeddings = ragas_emb

    # ── Run evaluation ────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  Running RAGAS evaluation (this may take a few minutes)…")
    print(f"{'='*65}\n")

    # Filter to only the 4 columns RAGAS needs
    eval_dataset = dataset.select_columns(
        ["question", "answer", "contexts", "ground_truth"]
    )

    # batch_size=1: send one question at a time to Ollama.
    # Parallel calls overwhelm Gemma2:9b locally and cause TimeoutError.
    result = evaluate(
        dataset    = eval_dataset,
        metrics    = metrics,
        batch_size = 1,
    )

    # ── Print results ─────────────────────────────────────────────
    import math
    import pandas as pd

    # Handle both old RAGAS (<0.1.x) and new RAGAS (0.2+) result formats
    scores = None
    try:
        if hasattr(result, 'scores'):
            raw = result.scores
            scores = pd.DataFrame(raw) if isinstance(raw, list) else raw.to_pandas()
        elif hasattr(result, 'to_pandas'):
            scores = result.to_pandas()
    except Exception:
        scores = None

    def _safe(v):
        """Return 0.0 for NaN/None/inf — timeouts produce NaN in RAGAS."""
        try:
            f = float(v)
            return 0.0 if (math.isnan(f) or math.isinf(f)) else round(f, 4)
        except Exception:
            return 0.0

    def _get_metric(key):
        # dict-style access (aggregate mean across all questions)
        try:
            return _safe(result[key])
        except Exception:
            pass
        # fallback: compute nanmean from per-question scores
        if scores is not None and key in scores.columns:
            col = scores[key].dropna()
            return _safe(col.mean()) if len(col) else 0.0
        return 0.0

    METRIC_KEYS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

    summary = {k: _get_metric(k) for k in METRIC_KEYS}

    # Count how many questions had at least one timeout (NaN in any metric)
    n_timeout = 0
    if scores is not None:
        existing = [k for k in METRIC_KEYS if k in scores.columns]
        if existing:
            n_timeout = int(scores[existing].isna().any(axis=1).sum())

    valid_scores = [v for v in summary.values() if v > 0.0]
    summary["ragas_score"] = round(sum(valid_scores) / len(valid_scores), 4) if valid_scores else 0.0

    print(f"\n{'='*65}")
    print("  RAGAS EVALUATION RESULTS")
    print(f"{'='*65}")
    print(f"  Questions evaluated : {len(dataset)}")
    print(f"  Domain(s)           : {domain_filter}")
    if n_timeout:
        print(f"  ⚠ Timeout failures  : {n_timeout} question(s) — scores are averages over successful jobs only")
    print()

    labels = {
        "faithfulness":      "Faithfulness      (hallucination check)",
        "answer_relevancy":  "Answer relevancy  (on-topic check)",
        "context_precision": "Context precision (noisy retrieval check)",
        "context_recall":    "Context recall    (coverage check)",
    }
    for key, label in labels.items():
        v = summary[key]
        if v == 0.0:
            print(f"  {label}")
            print(f"    N/A  (all jobs timed out for this metric)")
            print()
            continue
        bar    = "█" * int(v * 30)
        status = "✅ GOOD" if v >= 0.75 else ("⚠️  OK" if v >= 0.55 else "❌ LOW")
        print(f"  {label}")
        print(f"    {v:.4f}  {bar}  {status}")
        print()

    print(f"  ─────────────────────────────────────────────────────")
    ragas_score = summary["ragas_score"]
    print(f"  RAGAS composite score : {ragas_score:.4f}  ", end="")
    if ragas_score >= 0.75:
        print("✅  STRONG")
    elif ragas_score >= 0.55:
        print("⚠️   ACCEPTABLE")
    else:
        print("❌  NEEDS IMPROVEMENT")
    print(f"{'='*65}\n")

    # ── Per-domain breakdown if both domains evaluated ─────────────
    if domain_filter == "all" and scores is not None:
        print("  Per-domain breakdown:")
        scores = scores.copy()
        scores["id"]     = list(dataset["id"])
        scores["domain"] = list(dataset["domain"])

        for d in ("traffic", "citizenship"):
            d_rows = scores[scores["domain"] == d]
            if len(d_rows):
                print(f"\n  [{d.upper()}]  n={len(d_rows)}")
                for key in METRIC_KEYS:
                    if key in d_rows.columns:
                        col = d_rows[key].dropna()
                        v   = _safe(col.mean()) if len(col) else 0.0
                        note = f"  ({len(d_rows) - len(col)} timed out)" if len(col) < len(d_rows) else ""
                        print(f"    {key:25s}: {v:.4f}{note}")

    # ── Save ──────────────────────────────────────────────────────
    output = {
        "summary":  summary,
        "per_question": scores.to_dict(orient="records") if scores is not None else [],
        "domain":   domain_filter,
        "n":        len(dataset),
    }

    if save:
        with open("ragas_results.json", "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print("  💾 Results saved → ragas_results.json")
        print("  Open eval_dashboard.html and load this file to visualize.\n")

    return output


# ─────────────────────────────────────────────────────────────────────
#  DEPENDENCY CHECK  —  friendly error if packages missing
# ─────────────────────────────────────────────────────────────────────

def check_deps():
    missing = []
    for pkg in ["ragas", "datasets", "langchain_openai", "langchain_huggingface"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("\n❌  Missing packages. Install with:")
        print(f"    pip install {' '.join(missing)}")
        print("\n    Full install for this script:")
        print("    pip install ragas datasets langchain-openai langchain-huggingface")
        raise SystemExit(1)


# ─────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="RAGAS evaluation for Nepal Legal RAG"
    )
    ap.add_argument(
        "--domain", default="all",
        choices=["all", "traffic", "citizenship"],
        help="Which domain to evaluate (default: all)"
    )
    ap.add_argument(
        "--n", type=int, default=0,
        help="Number of questions to run (0 = all). Use --n 5 for a quick test."
    )
    ap.add_argument(
        "--save", action="store_true",
        help="Save results to ragas_results.json"
    )
    args = ap.parse_args()

    check_deps()
    run_ragas(
        domain_filter = args.domain,
        n_questions   = args.n,
        save          = args.save,
    )