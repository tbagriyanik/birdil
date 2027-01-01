"""Bilingual (Turkish + English) yes/no/unsure question dataset.

Labels:
    0 -> evet / yes
    1 -> hayır / no
    2 -> bilmiyorum / unsure (not a yes/no question, open-ended, or unknown)
"""

import random
import re
import unicodedata

LABEL_NAMES = {0: "evet/yes", 1: "hayır/no", 2: "bilmiyorum/unsure"}

# ---------------------------------------------------------------------------
# 1. Curated Turkish examples
# ---------------------------------------------------------------------------

_TR_YES = [
    # Günlük sorular (olumlu)
    "Hava güzel mi?",
    "Bugün hava güneşli mi?",
    "Yemek yedin mi?",
    "Kahvaltı yaptın mı?",
    "Sen öğrenci misin?",
    "Bu kitap senin mi?",
    "Bugün cumartesi mi?",
    "Kahve içer misin?",
    "Çay ister misin?",
    "Kitap okumayı sever misin?",
    "Sinemaya gidelim mi?",
    "Bu doğru mu?",
    "Sen robot musun?",
    "Su gerekli mi?",
    "Kapı açık mı?",
    "Lamba yanık mı?",
    "Telefonun var mı?",
    "Bilgisayarın var mı?",
    "Araban var mı?",
    "Köpeğin var mı?",
    "Kedin var mı?",
    "Çocuğun var mı?",
    "Kardeşin var mı?",
    "İşin var mı?",
    "Paran var mı?",
    "Zamanın var mı?",
    "Bana yardımcı olur musun?",
    "Bunu yapabilir misin?",
    "Bunu anlıyor musun?",
    "Biliyor musun?",
    "Görüyor musun?",
    "Duydun mu?",
    "Bunu beğendin mi?",
    "Bu gerçek mi?",
    "Bu önemli mi?",
    "Bu acil mi?",
    "Bu kolay mı?",
    "Bu ucuz mu?",
    "Bu yeni mi?",
    "Bu sıcak mı?",
    "Bu temiz mi?",
    "Bu güvenli mi?",
    "Bu sağlıklı mı?",
    "Bu lezzetli mi?",
    "Bu güzel mi?",
    "Sen mutlu musun?",
    "Sen hazır mısın?",
    "Sen burada mısın?",
    "Sen evli misin?",
    "Sen iyi misin?",
    "İyisin değil mi?",
    "Gelmek ister misin?",
    "Yarın buluşalım mı?",
    "Müziği beğendin mi?",
    "Film güzel miydi?",
    "Toplantıya katılacak mısın?",
    "Ödevini bitirdin mi?",
    "Sınavı geçtin mi?",
    "Ücretsiz mi?",
    "Ücretli mi?",
    "İnternet çalışıyor mu?",
    "Şarjın var mı?",
    "Adres doğru mu?",
    "Dosyayı kaydettin mi?",
    "Mesajımı aldın mı?",
    "Tatil güzel geçti mi?",
    "Spor yapıyor musun?",
    "Yüzmeyi biliyor musun?",
    "İngilizce konuşuyor musun?",
    "Türkçe anlıyor musun?",
    "Bunu onaylıyor musun?",
    "Kabul ediyor musun?",
    "Emin misin?",
    "Uygun musun?",
    "Müsait misin?",
    "Hazırlandı mı?",
    "Başlayalım mı?",
    "Devam edelim mi?",
    "Tekrar edeyim mi?",
    "Yardım lazım mı?",
    # Kısa olumlu ifadeler
    "Evet",
    "Evet.",
    "Evet, elbette",
    "Evet, tamam",
    "Evet, doğru",
    "Evet, isterim",
    "Evet, geliyorum",
    "Evet, hazırım",
    "Evet, biliyorum",
    "Evet, anladım",
    "Evet, kabul",
    "Olur",
    "Olur tabii",
    "Tamam",
    "Tamamdır",
    "Doğru",
    "Kesinlikle",
    "Kesinlikle evet",
    "Tabii ki",
    "Elbette",
    "Kabul ediyorum",
    "Onaylıyorum",
    "Eminim",
    "Peki",
    "Aynen",
    "Katılıyorum",
    "Haklısın",
    "Harika, olur",
    "İyi olur",
    "Olabilir, evet",
    "Aynen öyle",
    "Doğrudur",
    "Anlaştık",
    "Söz",
    "Varım",
    "Geliyorum",
    "Yapabilirim",
    "Biliyorum",
    "Anlıyorum",
    # Doğru genel kültür / olgusal sorular
    "Dünya yuvarlak mı?",
    "Güneş bir yıldız mıdır?",
    "Su sıfır derecede donar mı?",
    "Ankara Türkiye'nin başkenti mi?",
    "Bir yılda on iki ay var mı?",
    "Bir haftada yedi gün var mı?",
    "İstanbul Türkiye'de mi?",
    "İnsanların oksijene ihtiyacı var mı?",
    "Kedi bir hayvan mıdır?",
    "Elma bir meyve midir?",
    "Ateş sıcak mıdır?",
    "Buz soğuk mudur?",
    "Kar beyaz mıdır?",
    "Gece karanlık mıdır?",
    "Türkiye Avrupa ve Asya'da mı?",
    "Pi sayısı 3.14'e yakın mı?",
    "Bir saat altmış dakika mı?",
    "Bir dakika altmış saniye mi?",
    "Kuşlar kanatlı mıdır?",
    "Balıklar suda yaşar mı?",
]

_TR_NO = [
    # Günlük olumsuz sorular
    "Hava kötü mü?",
    "Yemek yemedin mi?",
    "Kahvaltı yapmadın mı?",
    "Sen öğrenci değil misin?",
    "Bu kitap senin değil mi?",
    "Bugün cumartesi değil mi?",
    "Kahve içmez misin?",
    "Çay istemez misin?",
    "Kitap okumayı sevmiyor musun?",
    "Sinemaya gitmek istemiyor musun?",
    "Bu doğru değil mi?",
    "Sen robot değil misin?",
    "Su gerekli değil mi?",
    "Kapı açık değil mi?",
    "Lamba yanık değil mi?",
    "Telefonun yok mu?",
    "Bilgisayarın yok mu?",
    "Araban yok mu?",
    "Köpeğin yok mu?",
    "Kedin yok mu?",
    "Çocuğun yok mu?",
    "Kardeşin yok mu?",
    "İşin yok mu?",
    "Paran yok mu?",
    "Zamanın yok mu?",
    "Bana yardım etmiyor musun?",
    "Bunu yapamıyor musun?",
    "Bunu anlamıyor musun?",
    "Bunu bilmiyor musun?",
    "Bunu görmüyor musun?",
    "Duymadın mı?",
    "Bunu beğenmedin mi?",
    "Bu gerçek değil mi?",
    "Bu önemli değil mi?",
    "Bu acil değil mi?",
    "Bu kolay değil mi?",
    "Bu ucuz değil mi?",
    "Bu yeni değil mi?",
    "Bu sıcak değil mi?",
    "Bu temiz değil mi?",
    "Bu güvenli değil mi?",
    "Bu sağlıklı değil mi?",
    "Bu lezzetli değil mi?",
    "Bu güzel değil mi?",
    "Sen mutlu değil misin?",
    "Sen hazır değil misin?",
    "Sen burada değil misin?",
    "Sen evli değil misin?",
    "Sen iyi değil misin?",
    "Gelmek istemiyor musun?",
    "Toplantıya katılmayacak mısın?",
    "Ödevini bitirmedin mi?",
    "Sınavı geçemedin mi?",
    "İnternet çalışmıyor mu?",
    "Şarjın yok mu?",
    "Adres doğru değil mi?",
    "Dosyayı kaydetmedin mi?",
    "Mesajımı almadın mı?",
    "Yüzmeyi bilmiyor musun?",
    "İngilizce konuşmuyor musun?",
    "Türkçe anlamıyor musun?",
    "Bunu onaylamıyor musun?",
    "Kabul etmiyor musun?",
    "Uygun değil misin?",
    "Müsait değil misin?",
    "Hazırlanmadı mı?",
    "Gelmedin mi?",
    "Gitmeyecek misin?",
    "Yapmayacak mısın?",
    "Yapmadın mı?",
    "Sevmiyor musun?",
    "İnanmıyor musun?",
    "Konuşmuyor musun?",
    "Yazmıyor musun?",
    "Okumuyor musun?",
    "Dinlemiyor musun?",
    "İzlemiyor musun?",
    "Oynamıyor musun?",
    "Çalışmıyor musun?",
    "Uyumuyor musun?",
    # Kısa olumsuz ifadeler
    "Hayır",
    "Hayır.",
    "Hayır, teşekkürler",
    "Hayır, yok",
    "Hayır, değil",
    "Hayır, istemiyorum",
    "Hayır, gelmiyorum",
    "Hayır, bilmiyorum",
    "Hayır, katılmıyorum",
    "Hayır, olmaz",
    "Yok",
    "Yok, teşekkürler",
    "Değil",
    "Olmaz",
    "Kabul etmiyorum",
    "Reddediyorum",
    "Kesinlikle hayır",
    "Tabii ki değil",
    "Asla",
    "Asla olmaz",
    "Hiç sanmıyorum",
    "Katılmıyorum",
    "Yanlış",
    "Doğru değil",
    "İstemiyorum",
    "Yapamam",
    "Gelmeyeceğim",
    "Mümkün değil",
    "Hiçbir şekilde",
    "Öyle değil",
    "Hiç yok",
    "Olamaz",
    "İmkansız",
    "Alakası yok",
    "Gerek yok",
    # Yanlış genel kültür / olgusal sorular
    "Dünya düz müdür?",
    "Güneş bir gezegen midir?",
    "Su yüz derecede donar mı?",
    "İstanbul Türkiye'nin başkenti mi?",
    "Bir yılda on ay var mı?",
    "Bir haftada beş gün var mı?",
    "Paris Türkiye'de mi?",
    "Kedi bir bitki midir?",
    "Elma bir sebze midir?",
    "Ateş soğuk mudur?",
    "Buz sıcak mıdır?",
    "Kar siyah mıdır?",
    "Gündüz karanlık mıdır?",
    "Bir saat yüz dakika mı?",
    "Bir dakika on saniye mi?",
    "Balıklar karada yaşar mı?",
    "İnsanlar uçabilir mi?",
    "Kışın kar sıcak olur mu?",
    "Ağaçlar konuşabilir mi?",
    "Taşlar canlı mıdır?",
]

_TR_UNSURE = [
    # Açık uçlu sorular (ne/nerede/nasıl/neden/kim/hangi/kaç)
    "Bu ne?",
    "Adın ne?",
    "Sen kimsin?",
    "Sen nerelisin?",
    "Hangi şehirde yaşıyorsun?",
    "Saat kaç?",
    "Tarih ne?",
    "Hangi aydayız?",
    "Bu hangi renk?",
    "Bu kime ait?",
    "Nerede?",
    "Nasıl gidilir?",
    "Ne zaman?",
    "Neden?",
    "Ne demek?",
    "Hangi dil?",
    "Kaç yaşındasın?",
    "Mesleğin ne?",
    "Hobin ne?",
    "En sevdiğin renk ne?",
    "En sevdiğin yemek ne?",
    "İçecek olarak ne istersin?",
    "Hangi kitabı okuyorsun?",
    "Hangi filmi izledin?",
    "Bu şarkının adı ne?",
    "Hangi oyunu oynuyorsun?",
    "Hangi uygulamayı kullanıyorsun?",
    "Web sitesi adresi ne?",
    "Adres ne?",
    "Telefon numaran ne?",
    "Şifre ne?",
    "Kod ne?",
    "Komut ne?",
    "İsim ne?",
    "Soyisim ne?",
    "Doğum tarihin ne?",
    "Doğum yerin ne?",
    "Vatandaşlığın ne?",
    "Hangi dili konuşuyorsun?",
    "Medeni durumun ne?",
    "Kaç çocuğun var?",
    "Eğitim durumun ne?",
    "Çalışma durumun ne?",
    "Maaşın ne kadar?",
    "Fiyatı ne kadar?",
    "Maliyeti ne?",
    "Bütçen ne kadar?",
    "Harcaman ne kadar?",
    "Vergi oranı ne?",
    "Ücreti ne kadar?",
    "Hava nasıl?",
    "Hava nasıl",
    "Nasılsın?",
    "Nasılsın",
    "Ne yapıyorsun?",
    "Ne yapıyorsun",
    "Ne düşünüyorsun?",
    "Kim geldi?",
    "Nereye gidiyorsun?",
    "Nasıl çalışıyor?",
    "Niçin böyle oldu?",
    "Hangisini tercih edersin?",
    "Kaç tane lazım?",
    "Ne kadar sürer?",
    "Toplantı ne zaman başlayacak?",
    "Otobüs saat kaçta geliyor?",
    "Yarın ne yapalım?",
    "Bu konuda fikrin ne?",
    "Hangi yoldan gidelim?",
    "Kim kazandı?",
    "Maç kaç kaç bitti?",
    "Haberlerde ne var?",
    "Film nasıl bitti?",
    "Sorun nedir?",
    "Çözüm ne?",
    "Bir sonraki adım ne?",
    "Nerede kaldın?",
    "Neden geç kaldın?",
    "Bunu nasıl çözeriz?",
    "Hangi marka daha iyi?",
    "Hangi renk yakışır?",
    "Ne zaman döneceksin?",
    "Burası neresi?",
    "Şu kim?",
    "Bu ne işe yarar?",
    # Belirsizlik / bilmiyorum ifadeleri
    "Bilmiyorum",
    "Bilmiyorum.",
    "Emin değilim",
    "Hiç emin değilim",
    "Belki",
    "Belki de",
    "Kesin bilmiyorum",
    "Fikrim yok",
    "Hiçbir fikrim yok",
    "Bilmiyorum, belki",
    "Şüpheliyim",
    "Biraz kararsızım",
    "Kararsızım",
    "Olabilir de olmayabilir de",
    "Duruma göre değişir",
    "Fark etmez",
    "Belli değil",
    "Henüz bilmiyorum",
    "Araştırmam lazım",
    "Kontrol etmeliyim",
    "Bakmam lazım",
    "Söylemek zor",
    "Tam olarak bilmiyorum",
    "Kısmen",
    "Ne evet ne hayır",
    "Muhtemelen ama emin değilim",
    "Tahmin edemem",
    "Aklımda değil",
    "Hatırlamıyorum",
    "Bilemiyorum",
    "Bakacağız",
    "Zaman gösterecek",
    "Bir fikrim yok",
    "Sanırım bilmiyorum",
    # Belirsiz / geleceğe dair veya öznel sorular
    "Yarın yağmur yağar mı?",
    "Bu yıl kar yağar mı?",
    "Gelecekte ne olacak?",
    "Sınav zor mu olacak?",
    "Bu iş tutar mı?",
    "Maçı kim kazanır?",
    "Altın yükselir mi?",
    "Dolar düşer mi?",
    "Uçak rötar yapar mı?",
    "O bana yazar mı?",
    # Selamlaşma / emir / soru olmayan cümleler
    "Merhaba",
    "Selam",
    "Günaydın",
    "İyi akşamlar",
    "Teşekkürler",
    "Rica ederim",
    "Görüşürüz",
    "Hoşça kal",
    "Lütfen yardım et",
    "Bana bir hikaye anlat",
    "Şarkı söyle",
    "Bugün pazartesi",
    "Hava çok güzel",
    "Kapıyı kapat",
    "Sessiz ol",
    "Buraya gel",
    "Biraz bekle",
    "Beni dinle",
    "Tekrar dene",
    "Hemen başla",
]

# ---------------------------------------------------------------------------
# 2. Curated English examples
# ---------------------------------------------------------------------------

_EN_YES = [
    # Daily yes questions
    "Is the weather nice?",
    "Is it sunny today?",
    "Did you eat?",
    "Did you have breakfast?",
    "Are you a student?",
    "Is this book yours?",
    "Is today Saturday?",
    "Do you drink coffee?",
    "Would you like some tea?",
    "Do you like reading books?",
    "Shall we go to the cinema?",
    "Is this correct?",
    "Are you a robot?",
    "Is water necessary?",
    "Is the door open?",
    "Is the light on?",
    "Do you have a phone?",
    "Do you have a computer?",
    "Do you have a car?",
    "Do you have a dog?",
    "Do you have a cat?",
    "Do you have children?",
    "Do you have siblings?",
    "Do you have a job?",
    "Do you have money?",
    "Do you have time?",
    "Can you help me?",
    "Can you do this?",
    "Do you understand this?",
    "Do you know?",
    "Do you see it?",
    "Did you hear?",
    "Did you like this?",
    "Is this real?",
    "Is this important?",
    "Is this urgent?",
    "Is this easy?",
    "Is this cheap?",
    "Is this new?",
    "Is this hot?",
    "Is this clean?",
    "Is this safe?",
    "Is this healthy?",
    "Is this tasty?",
    "Is this beautiful?",
    "Are you happy?",
    "Are you ready?",
    "Are you here?",
    "Are you married?",
    "Are you okay?",
    "Do you want to come?",
    "Shall we meet tomorrow?",
    "Did you like the music?",
    "Was the movie good?",
    "Will you join the meeting?",
    "Did you finish your homework?",
    "Did you pass the exam?",
    "Is it free?",
    "Does the internet work?",
    "Do you have battery left?",
    "Is the address correct?",
    "Did you save the file?",
    "Did you get my message?",
    "Did you enjoy your vacation?",
    "Do you play sports?",
    "Do you know how to swim?",
    "Do you speak English?",
    "Do you understand Turkish?",
    "Do you approve this?",
    "Do you accept?",
    "Are you sure?",
    "Are you available?",
    "Is it ready?",
    "Shall we start?",
    "Shall we continue?",
    "Should I repeat it?",
    "Do you need help?",
    "Do you believe it?",
    "Are you listening?",
    "Are you working?",
    # Short affirmative replies
    "Yes",
    "Yes.",
    "Yeah",
    "Yep",
    "Sure",
    "Okay",
    "OK",
    "Absolutely",
    "Certainly",
    "Of course",
    "Definitely",
    "I agree",
    "I accept",
    "Yes, sure",
    "Yeah, okay",
    "Absolutely yes",
    "Of course yes",
    "Indeed",
    "That's right",
    "Correct",
    "True",
    "Right",
    "You're right",
    "Sounds good",
    "Works for me",
    "I think so",
    "Yes, please",
    "Yes, I do",
    "Yes, I am",
    "Yes, I can",
    "Yes, I will",
    "Definitely yes",
    "Count me in",
    "I'm ready",
    "Confirmed",
    "Approved",
    # True factual questions
    "Is the Earth round?",
    "Is the Sun a star?",
    "Does water freeze at zero degrees Celsius?",
    "Is Ankara the capital of Turkey?",
    "Are there twelve months in a year?",
    "Are there seven days in a week?",
    "Is Istanbul in Turkey?",
    "Do humans need oxygen?",
    "Is a cat an animal?",
    "Is an apple a fruit?",
    "Is fire hot?",
    "Is ice cold?",
    "Is snow white?",
    "Is night dark?",
    "Is an hour sixty minutes?",
    "Is a minute sixty seconds?",
    "Do birds have wings?",
    "Do fish live in water?",
    "Is Paris the capital of France?",
    "Is Tokyo in Japan?",
]

_EN_NO = [
    # Daily negative questions
    "Is the weather bad?",
    "Did you not eat?",
    "Are you not a student?",
    "Is this book not yours?",
    "Is today not Saturday?",
    "Do you not drink coffee?",
    "Do you not like reading books?",
    "Do you not want to go to the cinema?",
    "Is this not correct?",
    "Are you not a robot?",
    "Is water not needed?",
    "Is the door not open?",
    "Is the light not on?",
    "Do you not have a phone?",
    "Do you not have a computer?",
    "Do you not have a car?",
    "Do you not have a dog?",
    "Do you not have a cat?",
    "Do you not have children?",
    "Do you not have siblings?",
    "Do you not have a job?",
    "Do you not have money?",
    "Do you not have time?",
    "Can you not help me?",
    "Can you not do this?",
    "Do you not understand this?",
    "Do you not know?",
    "Do you not see it?",
    "Did you not hear?",
    "Did you not like this?",
    "Is this not real?",
    "Is this not important?",
    "Is this not urgent?",
    "Is this not easy?",
    "Is this not cheap?",
    "Is this not new?",
    "Is this not hot?",
    "Is this not clean?",
    "Is this not safe?",
    "Is this not healthy?",
    "Is this not tasty?",
    "Is this not beautiful?",
    "Are you not happy?",
    "Are you not ready?",
    "Are you not here?",
    "Are you not married?",
    "Are you not okay?",
    "Did you not come?",
    "Will you not go?",
    "Will you not do it?",
    "Did you not do it?",
    "Do you not love it?",
    "Do you not believe it?",
    "Are you not speaking?",
    "Are you not writing?",
    "Are you not reading?",
    "Are you not listening?",
    "Are you not watching?",
    "Are you not playing?",
    "Are you not working?",
    "Are you not sleeping?",
    "Isn't it working?",
    "Don't you like it?",
    "Can't you come?",
    "Won't you help?",
    "Didn't you finish?",
    "Haven't you tried?",
    "Isn't it ready?",
    "Aren't you sure?",
    "Don't you have time?",
    "Isn't that wrong?",
    "Aren't you tired?",
    "Don't you agree?",
    "Isn't it cold?",
    "Won't it rain?",
    # Short negative replies
    "No",
    "No.",
    "Nope",
    "Nah",
    "Not really",
    "I disagree",
    "I don't think so",
    "Absolutely not",
    "Of course not",
    "No, nope",
    "No way",
    "I don't agree",
    "Not at all",
    "No, thank you",
    "Never",
    "False",
    "Incorrect",
    "Wrong",
    "No, I don't",
    "No, I'm not",
    "No, I can't",
    "No, I won't",
    "No, thanks",
    "I refuse",
    "I reject",
    "Definitely not",
    "Certainly not",
    "Impossible",
    "Not possible",
    "No chance",
    "I don't want to",
    "Negative",
    "None",
    "Not yet",
    "Hardly",
    # False factual questions
    "Is the Earth flat?",
    "Is the Sun a planet?",
    "Does water freeze at 100 degrees Celsius?",
    "Is Istanbul the capital of Turkey?",
    "Are there ten months in a year?",
    "Are there five days in a week?",
    "Is Paris in Turkey?",
    "Is a cat a plant?",
    "Is an apple a vegetable?",
    "Is fire cold?",
    "Is ice hot?",
    "Is snow black?",
    "Is noon dark?",
    "Is an hour one hundred minutes?",
    "Is a minute ten seconds?",
    "Do fish live on land?",
    "Can humans fly naturally?",
    "Are stones alive?",
    "Can trees talk?",
    "Is London in Germany?",
]

_EN_UNSURE = [
    # Open-ended WH questions
    "What is this?",
    "What is your name?",
    "Who are you?",
    "Where are you from?",
    "Which city do you live in?",
    "What time is it?",
    "What is the date?",
    "Which month is it?",
    "What color is this?",
    "Whose is this?",
    "Where?",
    "How do I get there?",
    "When?",
    "Why?",
    "What does it mean?",
    "Which language?",
    "How old are you?",
    "What is your job?",
    "What is your hobby?",
    "What is your favorite color?",
    "What is your favorite food?",
    "What drink would you like?",
    "Which book are you reading?",
    "Which movie did you watch?",
    "What is this song called?",
    "What game are you playing?",
    "Which app do you use?",
    "What is the website?",
    "What is the address?",
    "What is the phone number?",
    "What is the password?",
    "What is the code?",
    "What is the command?",
    "What is the surname?",
    "What is the birth date?",
    "What is the birth place?",
    "What is the citizenship?",
    "What is the marital status?",
    "How many children do you have?",
    "What is your education?",
    "What is your work status?",
    "What is the income?",
    "What is the salary?",
    "What is the price?",
    "What is the cost?",
    "What is the budget?",
    "What is the expense?",
    "What is the profit?",
    "What is the loss?",
    "What is the interest rate?",
    "How is the weather?",
    "How is the weather",
    "How are you?",
    "How are you",
    "What are you doing?",
    "What are you doing",
    "What do you think?",
    "Who arrived?",
    "Where are you going?",
    "How does it work?",
    "Why did this happen?",
    "Which one do you prefer?",
    "How many do we need?",
    "How long will it take?",
    "When does the meeting start?",
    "What time does the bus arrive?",
    "What should we do tomorrow?",
    "What is your opinion on this?",
    "Which road should we take?",
    "Who won?",
    "What was the final score?",
    "What is in the news?",
    "How did the movie end?",
    "What is the problem?",
    "What is the solution?",
    "What is the next step?",
    "Where were you?",
    "Why are you late?",
    "How can we fix this?",
    "Which brand is better?",
    "Which color suits me?",
    "When will you return?",
    "Where is this place?",
    "Who is that?",
    "What is this used for?",
    # Uncertainty replies
    "I don't know",
    "I don't know.",
    "Not sure",
    "I'm not sure",
    "Maybe",
    "Perhaps",
    "I have no idea",
    "Unsure",
    "Could be",
    "I don't know, maybe",
    "Not really sure",
    "I am unsure",
    "I have no clue",
    "It depends",
    "Hard to say",
    "Who knows",
    "I'm undecided",
    "I can't tell",
    "Not certain",
    "Doubtful",
    "Uncertain",
    "I haven't decided",
    "Let me check",
    "I need to think",
    "Wait and see",
    "Hard to tell",
    "No idea",
    "I'm not certain",
    "Possibly",
    "Neither yes nor no",
    "Partially",
    "Somewhat",
    "I forgot",
    "I don't remember",
    "Beats me",
    # Uncertain future / speculative questions
    "Will it rain tomorrow?",
    "Will it snow this year?",
    "What will happen in the future?",
    "Will the exam be hard?",
    "Will this business succeed?",
    "Who will win the match?",
    "Will gold go up?",
    "Will the flight be delayed?",
    # Greetings / commands / statements (not yes/no)
    "Hello",
    "Hi",
    "Good morning",
    "Good evening",
    "Thank you",
    "You're welcome",
    "Goodbye",
    "See you later",
    "Please help me",
    "Tell me a story",
    "Sing a song",
    "Today is Monday",
    "The weather is nice",
    "Close the door",
    "Be quiet",
    "Come here",
    "Wait a second",
    "Listen to me",
    "Try again",
    "Start now",
]

# ---------------------------------------------------------------------------
# 3. Programmatic adjective/noun & math generators (deterministic)
# ---------------------------------------------------------------------------

_TR_ADJ_PAIRS = [
    ("önemli", "önemsiz"),
    ("acil", "aciliyet gerektirmeyen"),
    ("zor", "kolay"),
    ("ucuz", "pahalı"),
    ("yeni", "eski"),
    ("büyük", "küçük"),
    ("uzun", "kısa"),
    ("sıcak", "soğuk"),
    ("açık", "kapalı"),
    ("dolu", "boş"),
    ("temiz", "kirli"),
    ("güvenli", "tehlikeli"),
    ("sağlıklı", "sağlıksız"),
    ("lezzetli", "lezzetsiz"),
    ("güzel", "çirkin"),
    ("doğru", "yanlış"),
    ("hızlı", "yavaş"),
    ("ağır", "hafif"),
    ("erken", "geç"),
    ("yakın", "uzak"),
    ("aktif", "pasif"),
    ("uygun", "uygunsuz"),
    ("mümkün", "imkansız"),
    ("gerekli", "gereksiz"),
    ("faydalı", "zararlı"),
]

_EN_ADJ_PAIRS = [
    ("important", "unimportant"),
    ("urgent", "non-urgent"),
    ("hard", "easy"),
    ("cheap", "expensive"),
    ("new", "old"),
    ("big", "small"),
    ("long", "short"),
    ("hot", "cold"),
    ("open", "closed"),
    ("full", "empty"),
    ("clean", "dirty"),
    ("safe", "dangerous"),
    ("healthy", "unhealthy"),
    ("tasty", "tasteless"),
    ("beautiful", "ugly"),
    ("correct", "incorrect"),
    ("fast", "slow"),
    ("heavy", "light"),
    ("early", "late"),
    ("near", "far"),
    ("active", "passive"),
    ("suitable", "unsuitable"),
    ("possible", "impossible"),
    ("necessary", "unnecessary"),
    ("useful", "harmful"),
]

_TR_NOUNS_FOR_WH = [
    "kitap", "film", "şarkı", "oyun", "yemek", "içecek", "renk",
    "şehir", "ülke", "marka", "model", "tarih", "saat", "adres",
    "numara", "dosya", "klasör", "proje", "plan", "hedef",
    "kural", "süre", "konu", "sebep", "sonuç",
]

_EN_NOUNS_FOR_WH = [
    "book", "movie", "song", "game", "food", "drink", "color",
    "city", "country", "brand", "model", "date", "time", "address",
    "number", "file", "folder", "project", "plan", "goal",
    "rule", "duration", "topic", "reason", "result",
]


# Turkish question/emphatic particles. The model should not overfit to only
# ``mı/mi``: real users also write ``mu/mü``, emphatic forms, and past-tense
# variants such as ``miydi``.
_TR_SUFFIXES = [
    "mı", "mi", "mu", "mü",
    "mıdır", "midir", "mudur", "müdür",
    "mıydı", "miydi", "muydu", "müydü",
]


def _generate_tr_suffix_examples():
    """Generate balanced adjective questions for all Turkish particle forms."""
    examples = []
    for positive, negative in _TR_ADJ_PAIRS:
        for suffix in _TR_SUFFIXES:
            examples.extend([
                (f"Bu {positive} {suffix}?", 0),
                (f"Bu gerçekten {positive} {suffix}?", 0),
                (f"Bu {positive} değil {suffix}?", 1),
                (f"Bu hiç {positive} değil {suffix}?", 1),
                (f"Bu {negative} {suffix}?", 1),
            ])

    # Common noun/copula patterns extend suffix coverage beyond adjectives.
    subjects = [
        ("Sen öğrenci", 0), ("Sen robot", 0), ("Bu kitap senin", 0),
        ("Kapı açık", 0), ("Hava güzel", 0), ("Toplantı hazır", 0),
    ]
    for stem, label in subjects:
        for suffix in _TR_SUFFIXES:
            examples.append((f"{stem} {suffix}?", label))
            examples.append((f"{stem} değil {suffix}?", 1 - label))
    return examples


def _tr_suffix(text: str, suffix: str) -> str:
    """Attach a Turkish question/emphatic suffix to a math statement."""
    return f"{text} {suffix}?"


def _generate_math_examples(seed: int = 42):
    """Generate clean, non-overlapping arithmetic yes/no examples (TR + EN).

    Keeps the dataset small enough for fast CPU training while covering all
    Turkish suffix variations so that 'mı/mi/mıdır/midir' behave identically.
    """
    rng = random.Random(seed)
    examples = []
    seen = set()

    def add(text: str, label: int):
        key = text.strip().lower()
        if key not in seen:
            seen.add(key)
            examples.append((text, label))

    # Focused set of math facts with ALL Turkish suffix variations
    # This guarantees suffix consistency without exploding the dataset.
    focus_facts = [
        (2, 3, 5, "+"), (8, 2, 6, "-"), (5, 3, 2, "-"),
        (3, 4, 12, "*"), (8, 2, 4, "/"), (10, 2, 5, "/"),
        (1, 1, 2, "+"), (5, 5, 10, "+"), (7, 2, 5, "-"),
        (2, 2, 4, "*"), (100, 10, 10, "/"),
    ]
    wrong_facts = [
        (2, 3, 6, "+"), (8, 2, 5, "-"), (5, 3, 1, "-"),
        (3, 4, 11, "*"), (8, 2, 3, "/"), (10, 2, 4, "/"),
        (1, 1, 3, "+"), (5, 5, 11, "+"), (7, 2, 4, "-"),
        (2, 2, 5, "*"), (100, 10, 9, "/"),
        # Extra emphasis on commonly confused facts
        (2, 3, 1, "-"),   # 2-3 = -1, not 1
        (2, 3, 0, "-"),   # 2-3 = -1, not 0
        (2, 3, 2, "-"),   # 2-3 = -1, not 2
        (2, 3, -2, "-"),  # 2-3 = -1, not -2
        (2, 3, 5, "*"),   # 2*3 = 6, not 5
        (2, 3, 7, "*"),   # 2*3 = 6, not 7
        (2, 3, 4, "*"),   # 2*3 = 6, not 4
    ]
    for a, b, ans, op in focus_facts:
        for suf in _TR_SUFFIXES:
            if op == "+":
                add(_tr_suffix(f"{a}+{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}+{b} {ans}", suf), 0)
            elif op == "-":
                add(_tr_suffix(f"{a}-{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}-{b} {ans}", suf), 0)
            elif op == "*":
                add(_tr_suffix(f"{a}*{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}*{b} {ans}", suf), 0)
            elif op == "/":
                add(_tr_suffix(f"{a}/{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}/{b} {ans}", suf), 0)
    for a, b, wrong, op in wrong_facts:
        for suf in _TR_SUFFIXES:
            if op == "+":
                add(_tr_suffix(f"{a}+{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}+{b} {wrong}", suf), 1)
            elif op == "-":
                add(_tr_suffix(f"{a}-{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}-{b} {wrong}", suf), 1)
            elif op == "*":
                add(_tr_suffix(f"{a}*{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}*{b} {wrong}", suf), 1)
            elif op == "/":
                add(_tr_suffix(f"{a}/{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}/{b} {wrong}", suf), 1)

    # Randomized math (smaller, fewer suffix variations to keep dataset bounded)
    # Addition (0..15)
    for _ in range(40):
        a = rng.randint(1, 15)
        b = rng.randint(1, 15)
        ans = a + b
        wrong = ans + rng.choice([-2, -1, 1, 2])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}+{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}+{b} = {wrong}", suf), 1)
        add(f"Is {a}+{b} equal to {ans}?", 0)
        add(f"Is {a}+{b} equal to {wrong}?", 1)
        add(f"{a}+{b} = {ans}?", 0)
        add(f"{a}+{b} = {wrong}?", 1)

    # Subtraction (1..20)
    for _ in range(35):
        a = rng.randint(2, 20)
        b = rng.randint(1, a)
        ans = a - b
        wrong = ans + rng.choice([-2, -1, 1, 2])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}-{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}-{b} = {wrong}", suf), 1)
        add(f"Is {a}-{b} equal to {ans}?", 0)
        add(f"Is {a}-{b} equal to {wrong}?", 1)

    # Multiplication (1..10)
    for _ in range(30):
        a = rng.randint(1, 10)
        b = rng.randint(1, 10)
        ans = a * b
        wrong = ans + rng.choice([-3, -2, -1, 1, 2, 3])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}*{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}*{b} = {wrong}", suf), 1)
        add(f"Is {a}*{b} equal to {ans}?", 0)
        add(f"Is {a}*{b} equal to {wrong}?", 1)

    # Division (exact integer results)
    for _ in range(20):
        b = rng.randint(2, 10)
        ans = rng.randint(1, 12)
        a = b * ans
        wrong = ans + rng.choice([-2, -1, 1, 2])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}/{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}/{b} = {wrong}", suf), 1)
        add(f"Is {a}/{b} equal to {ans}?", 0)
        add(f"Is {a}/{b} equal to {wrong}?", 1)

    return examples


def _generate_template_examples():
    """Generate clean adjective & open-ended (unsure) variations."""
    examples = []

    # Turkish adjective polarity templates
    for pos, _ in _TR_ADJ_PAIRS:
        examples.append((f"Bu {pos} mi?" if pos[-1] in "ei" else
                         f"Bu {pos} mı?" if pos[-1] in "aı" else
                         f"Bu {pos} mu?" if pos[-1] in "ou" else
                         f"Bu {pos} mü?" if pos[-1] in "öü" else
                         f"Bu {pos} mı?", 0))
        examples.append((f"Bu {pos} değil mi?", 1))
        examples.append((f"Bu gerçekten {pos} mı?" if pos[-1] in "aı" else
                         f"Bu gerçekten {pos} mi?" if pos[-1] in "ei" else
                         f"Bu gerçekten {pos} mu?" if pos[-1] in "ou" else
                         f"Bu gerçekten {pos} mü?", 0))
        examples.append((f"Bu hiç {pos} değil mi?", 1))

    # English adjective polarity templates
    for pos, _ in _EN_ADJ_PAIRS:
        examples.append((f"Is this {pos}?", 0))
        examples.append((f"Is this not {pos}?", 1))
        examples.append((f"Is it really {pos}?", 0))
        examples.append((f"Isn't this {pos}?", 1))

    # Turkish open-ended WH templates -> class 2 (unsure)
    for noun in _TR_NOUNS_FOR_WH:
        examples.append((f"Hangi {noun} daha iyi?", 2))
        examples.append((f"Bu {noun} ne işe yarar?", 2))
        examples.append((f"En sevdiğin {noun} hangisi?", 2))
        examples.append((f"Bu {noun} nerede?", 2))
        examples.append((f"Yeni {noun} nasıl?", 2))
        examples.append((f"Bu {noun} ne zaman gelecek?", 2))
        examples.append((f"Bize hangi {noun} lazım?", 2))
        examples.append((f"Bu {noun} kime ait?", 2))

    # English open-ended WH templates -> class 2 (unsure)
    for noun in _EN_NOUNS_FOR_WH:
        examples.append((f"Which {noun} is better?", 2))
        examples.append((f"What is this {noun} for?", 2))
        examples.append((f"What is your favorite {noun}?", 2))
        examples.append((f"Where is the {noun}?", 2))
        examples.append((f"How is the new {noun}?", 2))
        examples.append((f"When will the {noun} arrive?", 2))
        examples.append((f"Which {noun} do we need?", 2))
        examples.append((f"Whose {noun} is this?", 2))

    return examples


def _build_datasets(seed: int = 42):
    """Assemble deduplicated, conflict-free, balanced TRAIN_DATA and disjoint EVAL_DATA."""
    raw = []
    for t in _TR_YES:
        raw.append((t, 0))
    for t in _TR_NO:
        raw.append((t, 1))
    for t in _TR_UNSURE:
        raw.append((t, 2))
    for t in _EN_YES:
        raw.append((t, 0))
    for t in _EN_NO:
        raw.append((t, 1))
    for t in _EN_UNSURE:
        raw.append((t, 2))

    raw.extend(_generate_template_examples())
    raw.extend(_generate_tr_suffix_examples())
    raw.extend(_generate_math_examples(seed=seed))

    # Deduplicate (case-insensitive) and drop any conflicting labels
    by_text = {}
    conflicts = set()
    for text, label in raw:
        clean = _normalize_text(text)
        key = _dedup_key(clean)
        if not key:
            continue
        if key in by_text and by_text[key][1] != label:
            conflicts.add(key)
        elif key not in by_text:
            by_text[key] = (clean, label)

    for key in conflicts:
        del by_text[key]

    # Group by class for stratified train/eval split
    by_class = {0: [], 1: [], 2: []}
    for item in by_text.values():
        by_class[item[1]].append(item)

    rng = random.Random(seed)
    eval_per_class = 50
    train_data = []
    eval_data = []

    for cls in (0, 1, 2):
        items = list(by_class[cls])
        rng.shuffle(items)
        eval_items = items[:eval_per_class]
        train_items = items[eval_per_class:]
        eval_data.extend(eval_items)
        train_data.extend(train_items)

    # Apply only to the training side. This keeps evaluation examples unseen
    # while teaching the character model common user input variations.
    eval_keys = {_dedup_key(text) for text, _ in eval_data}
    augmented = list(train_data)
    for text, label in train_data:
        variants = []
        if text.endswith("?"):
            variants.append(text[:-1])
        elif text and text[-1].isalnum():
            variants.append(text + "?")
        variants.append(re.sub(r"\s+", " ", text))
        for variant in variants:
            variant = _normalize_text(variant)
            key = _dedup_key(variant)
            if key and key not in eval_keys and key != _dedup_key(text):
                augmented.append((variant, label))

    # Keep augmentation bounded and deterministic so retraining is reproducible.
    rng.shuffle(augmented)
    train_data = augmented
    rng.shuffle(eval_data)
    return train_data, eval_data


def _normalize_text(text: str) -> str:
    """Normalize harmless formatting differences without changing meaning."""
    text = unicodedata.normalize("NFKC", str(text))
    text = " ".join(text.strip().split())
    return text


def _dedup_key(text: str) -> str:
    # casefold handles English case and Turkish Unicode more consistently than
    # lower(); punctuation is retained because it can carry question intent.
    return _normalize_text(text).casefold()


TRAIN_DATA, EVAL_DATA = _build_datasets(seed=42)


if __name__ == "__main__":
    from collections import Counter

    train_c = Counter(label for _, label in TRAIN_DATA)
    eval_c = Counter(label for _, label in EVAL_DATA)
    train_keys = {t.lower() for t, _ in TRAIN_DATA}
    eval_keys = {t.lower() for t, _ in EVAL_DATA}
    overlap = len(train_keys & eval_keys)

    print(f"Train examples: {len(TRAIN_DATA)}")
    print(f"Eval examples:  {len(EVAL_DATA)}")
    print(f"Train distribution: {dict(sorted(train_c.items()))}")
    print(f"Eval distribution:  {dict(sorted(eval_c.items()))}")
    print(f"Train/Eval overlap: {overlap}")
    print(f"Label names: {LABEL_NAMES}")
