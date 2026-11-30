"""Flask backend and NLP-based FAQ matching for Graphic Era Hill University."""

from flask import Flask, jsonify, render_template, request
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


app = Flask(__name__)

FALLBACK_ANSWER = (
    "Sorry, I couldn't understand your question. Please ask something related to college."
)
MAX_QUESTION_LENGTH = 500
MATCH_THRESHOLD = 0.16

# Policies and fees can change by campus, programme, and academic year. Refer
# students to official GEHU sources whenever current details are required.
FAQS = [
    {
        "category": "GEHU Information",
        "question": "How do I apply to Graphic Era Hill University (GEHU)?",
        "answer": "GEHU's official admissions portal says applications are completed online and admission is based on merit in the qualifying examination. Check the portal for programme-specific eligibility and deadlines: https://apply.gehu.ac.in/",
        "keywords": "GEHU Graphic Era Hill University apply admission online merit qualifying examination",
    },
    {
        "category": "GEHU Information",
        "question": "Which campuses does GEHU have?",
        "answer": "Graphic Era Hill University lists three campuses: Dehradun, Bhimtal, and Haldwani. Programme availability varies by campus, so check the official programme listing before applying.",
        "keywords": "GEHU campus location Dehradun Bhimtal Haldwani locations",
    },
    {
        "category": "GEHU Information",
        "question": "What programmes does GEHU offer?",
        "answer": "GEHU's admissions portal lists 70+ undergraduate, postgraduate, and diploma programmes across its three campuses. Browse the current programmes at https://apply.gehu.ac.in/",
        "keywords": "GEHU courses degrees UG undergraduate PG postgraduate diploma programmes departments",
    },
    {
        "category": "GEHU Information",
        "question": "Which academic year is GEHU currently accepting applications for?",
        "answer": "The GEHU admissions portal currently advertises applications for 2027–28. Admission dates can change, so confirm the current status and deadlines at https://apply.gehu.ac.in/",
        "keywords": "GEHU admissions open current intake session year 2027 2028",
    },
    {
        "category": "GEHU Information",
        "question": "How can I contact Graphic Era Hill University?",
        "answer": "GEHU's official website lists the toll-free number 1800 270 1280 and enquiry@gehu.ac.in. The Dehradun admissions page also lists admissions@gehu.ac.in. Verify contact details at https://gehu.ac.in/",
        "keywords": "GEHU contact phone telephone toll free email enquiry admissions help",
    },
    {
        "category": "GEHU Information",
        "question": "Where can I check GEHU course fees?",
        "answer": "GEHU publishes academic fee structures by campus and programme. The Dehradun fee list is at https://gehu.ac.in/dehradun/academic-fee-structures/; for another campus, use its official GEHU website or contact admissions.",
        "keywords": "GEHU tuition fees fee structure cost charges Dehradun Bhimtal Haldwani",
    },
    {
        "category": "GEHU Information",
        "question": "What scholarships does GEHU provide?",
        "answer": "GEHU lists merit-based academic scholarships and other concessions on its official scholarship page. Its admissions portal also advertises GECET scholarships up to 100% and a Uttarakhand-domicile fee concession. Eligibility and terms apply; confirm current details at https://gehu.ac.in/dehradun/scholarships/ and https://apply.gehu.ac.in/",
        "keywords": "GEHU GECET scholarship financial aid merit concession Uttarakhand domicile fee waiver provide offers offering",
    },
    {
        "category": "GEHU Information",
        "question": "How does GEHU's academic scholarship continue after admission?",
        "answer": "GEHU's scholarship page states that academic scholarship continuation depends on semester performance, including a minimum 7 SGPA and no backlog for the scholarship to apply in that semester. Check the current policy and programme fee structure before relying on these conditions.",
        "keywords": "GEHU maintain renew scholarship 7 SGPA backlog semester academic merit",
    },
    {
        "category": "GEHU Information",
        "question": "Where can I find GEHU's academic calendar?",
        "answer": "Academic calendars are published on the relevant GEHU campus website. The Dehradun calendar is at https://gehu.ac.in/dehradun/academics/calendar/; check your own campus site for its current schedule.",
        "keywords": "GEHU term dates semester holidays academic calendar schedule",
    },
    {
        "category": "GEHU Information",
        "question": "Does GEHU provide placement support?",
        "answer": "GEHU describes placement preparation and a placement team that connects students with opportunities. Placement participation and outcomes depend on the student and role; see https://gehu.ac.in/dehradun/placements/ for current information.",
        "keywords": "GEHU career placement jobs recruitment internship placement cell support",
    },
    {
        "category": "Admissions",
        "question": "How can I apply for admission to the college?",
        "answer": "Apply online through GEHU's official admissions portal. GEHU states that admission is based on merit in the qualifying examination; check the portal for your programme's eligibility, documents, and deadline: https://apply.gehu.ac.in/",
        "keywords": "apply application enroll enrollment admission process GEHU Graphic Era Hill",
    },
    {
        "category": "Admissions",
        "question": "What documents are required for admission?",
        "answer": "Required documents depend on the GEHU programme and applicant category. Check the document checklist in the current GEHU admissions portal before submitting your application.",
        "keywords": "paperwork certificates documents required admission",
    },
    {
        "category": "Admissions",
        "question": "What are the eligibility criteria for admission?",
        "answer": "Eligibility depends on the GEHU programme and your qualifying examination. Check the current programme listing at https://apply.gehu.ac.in/ or contact GEHU admissions.",
        "keywords": "qualifications requirements eligible criteria",
    },
    {
        "category": "Admissions",
        "question": "When does the admission application period open?",
        "answer": "GEHU's admissions portal currently advertises applications for 2027–28. Dates can change, so verify your programme's deadline at https://apply.gehu.ac.in/ or contact GEHU admissions.",
        "keywords": "admission start date open dates schedule",
    },
    {
        "category": "Admissions",
        "question": "Can I apply to more than one course?",
        "answer": "Application rules can vary by department. Check the admissions portal or ask the admissions office whether multiple program choices are allowed.",
        "keywords": "multiple programs courses applications choices",
    },
    {
        "category": "Admissions",
        "question": "How can I check my admission application status?",
        "answer": "Sign in to the admissions portal using your application credentials to view the latest status and any pending document requests.",
        "keywords": "track application submitted progress",
    },
    {
        "category": "Admissions",
        "question": "Is there an entrance examination for admission?",
        "answer": "GEHU states that admission is based on merit in the qualifying examination. Check the current notice for your specific programme to see whether any additional selection step applies.",
        "keywords": "entrance test exam interview selection",
    },
    {
        "category": "Admissions",
        "question": "How do I contact the admissions office?",
        "answer": "For GEHU enquiries, call 1800 270 1280 or email enquiry@gehu.ac.in. The Dehradun admissions page also lists admissions@gehu.ac.in. Include your application number if you have one.",
        "keywords": "admission office email phone contact help",
    },
    {
        "category": "Fees",
        "question": "How much are GEHU's college fees?",
        "answer": "GEHU fees vary by programme, campus, and academic year. Check the official fee structure for your campus and course; the Dehradun fee list is at https://gehu.ac.in/dehradun/academic-fee-structures/.",
        "keywords": "tuition cost price amount charges",
    },
    {
        "category": "Fees",
        "question": "How can I pay my tuition fees?",
        "answer": "Use the payment methods available in the student portal or listed in the current fee notice. Keep your payment receipt for your records.",
        "keywords": "pay payment tuition online bank",
    },
    {
        "category": "Fees",
        "question": "Can I pay fees in installments?",
        "answer": "Installment options depend on GEHU's current fee policy and programme. Check your fee notice or contact GEHU admissions/accounts before the payment deadline.",
        "keywords": "installment split monthly parts payment plan",
    },
    {
        "category": "Fees",
        "question": "Where can I download my fee receipt?",
        "answer": "After a successful payment, sign in to the student portal and look under fee payment history or receipts.",
        "keywords": "invoice proof transaction download receipt",
    },
    {
        "category": "Fees",
        "question": "What should I do if my fee payment failed?",
        "answer": "Check with your bank or payment provider before retrying. If money was deducted, contact the accounts office with the transaction reference and payment date.",
        "keywords": "failed transaction deducted money payment issue",
    },
    {
        "category": "Fees",
        "question": "Is there a late fee for overdue payments?",
        "answer": "Late-payment rules and charges are set by the current college fee policy. Check the fee notice or contact the accounts office.",
        "keywords": "overdue deadline penalty fine late fee",
    },
    {
        "category": "Fees",
        "question": "How can I request a fee refund?",
        "answer": "Submit a refund request to the accounts office with your student details and payment receipt. Refund eligibility follows the college's current policy.",
        "keywords": "return reimbursement reverse money cancellation",
    },
    {
        "category": "Courses",
        "question": "Which courses and programs does the college offer?",
        "answer": "GEHU lists 70+ undergraduate, postgraduate, and diploma programmes across Dehradun, Bhimtal, and Haldwani. Check https://apply.gehu.ac.in/ for the current programme and campus list.",
        "keywords": "degrees majors programs subjects curriculum",
    },
    {
        "category": "Courses",
        "question": "How long does a course take to complete?",
        "answer": "Programme duration depends on the GEHU course and study mode. Check the current programme details on https://apply.gehu.ac.in/ for the official duration.",
        "keywords": "course length duration years semesters",
    },
    {
        "category": "Courses",
        "question": "Can I change my course after enrollment?",
        "answer": "Course transfers are subject to department approval, seat availability, and academic rules. Contact your department office as soon as possible.",
        "keywords": "switch transfer change major program",
    },
    {
        "category": "Courses",
        "question": "Where can I find the course syllabus?",
        "answer": "Check your department's page or the learning management system for the latest syllabus and course outline.",
        "keywords": "curriculum topics outline subject content",
    },
    {
        "category": "Courses",
        "question": "Are online or distance-learning courses available?",
        "answer": "Availability depends on the program and academic year. Check the course catalog or contact the relevant department.",
        "keywords": "remote virtual online distance learning classes",
    },
    {
        "category": "Courses",
        "question": "How do I register for my semester courses?",
        "answer": "Sign in to the student portal during the course-registration period and follow the instructions from your department.",
        "keywords": "enroll subjects select register semester classes",
    },
    {
        "category": "Exams",
        "question": "When will the examination timetable be published?",
        "answer": "The examination timetable is announced by the examination office and shared through the student portal or college notice board.",
        "keywords": "exam schedule date calendar test",
    },
    {
        "category": "Exams",
        "question": "Where can I download my exam admit card?",
        "answer": "If admit cards are provided online, download yours from the student portal. Contact the examination office if it is missing.",
        "keywords": "hall ticket entry card examination",
    },
    {
        "category": "Exams",
        "question": "What should I bring to an examination?",
        "answer": "Bring your valid college identification and exam admit card, plus only the materials permitted by the exam instructions.",
        "keywords": "exam hall allowed items id requirements",
    },
    {
        "category": "Exams",
        "question": "What happens if I miss an examination?",
        "answer": "Contact the examination office immediately and provide any supporting documents. A make-up exam or other consideration depends on college rules.",
        "keywords": "absent missed exam retake makeup test",
    },
    {
        "category": "Exams",
        "question": "How can I apply for exam revaluation?",
        "answer": "Submit a revaluation request through the process announced by the examination office, within the stated deadline and with any required fee.",
        "keywords": "recheck reassessment review answer script marks",
    },
    {
        "category": "Exams",
        "question": "What is the examination office contact information?",
        "answer": "Find the examination office contact details on the college website or student portal. Include your student ID when you send an enquiry.",
        "keywords": "exam department email phone help",
    },
    {
        "category": "Attendance",
        "question": "What is the minimum attendance requirement?",
        "answer": "Attendance requirements are set by the college and may vary by course. Check your student handbook or ask your department for the current rule.",
        "keywords": "minimum attendance percentage eligibility classes",
    },
    {
        "category": "Attendance",
        "question": "How can I check my attendance?",
        "answer": "Sign in to the student portal or learning management system and open the attendance section. Contact your instructor if a record looks incorrect.",
        "keywords": "view attendance record presence absent",
    },
    {
        "category": "Attendance",
        "question": "How do I report an absence from class?",
        "answer": "Notify your instructor or department office as soon as possible and follow the college's procedure for submitting supporting documents.",
        "keywords": "missed lecture absent sick leave notify",
    },
    {
        "category": "Attendance",
        "question": "Can medical leave count toward attendance?",
        "answer": "Medical leave documentation may be considered under college policy, but it does not automatically change attendance records. Contact your department with your documents.",
        "keywords": "sick illness health certificate leave",
    },
    {
        "category": "Results",
        "question": "Where can I check my examination results?",
        "answer": "Check the results section of the student portal or the official announcement from the examination office.",
        "keywords": "marks grades score outcome result portal see view lookup transcript scorecard",
    },
    {
        "category": "Results",
        "question": "When will semester results be announced?",
        "answer": "Result dates are announced by the examination office. Check the student portal and official college notices for updates.",
        "keywords": "publish release date semester announcement",
    },
    {
        "category": "Results",
        "question": "What should I do if a result is missing or incorrect?",
        "answer": "Contact the examination office promptly with your student ID, course details, and a description of the issue.",
        "keywords": "wrong marks missing score discrepancy correction",
    },
    {
        "category": "Library",
        "question": "What are the library opening hours?",
        "answer": "Library hours can vary during exams and holidays. Check the library notice board or college website for today's schedule.",
        "keywords": "library timings open close hours schedule",
    },
    {
        "category": "Library",
        "question": "How do I borrow a book from the library?",
        "answer": "Use your valid student ID at the library desk or self-service system, and check the due date before leaving.",
        "keywords": "checkout issue take lend book",
    },
    {
        "category": "Library",
        "question": "How many books can I borrow at once?",
        "answer": "The borrowing limit depends on your student category and library policy. Ask the library desk or check your library account.",
        "keywords": "loan limit number books",
    },
    {
        "category": "Library",
        "question": "How can I renew a borrowed library book?",
        "answer": "If renewals are allowed, request one through your library account or at the library desk before the due date.",
        "keywords": "extend renewal due date book loan",
    },
    {
        "category": "Library",
        "question": "What is the fine for returning a book late?",
        "answer": "Late-return charges are defined by the library's current policy. Check your account or ask library staff for the amount due.",
        "keywords": "overdue penalty charge return book",
    },
    {
        "category": "Library",
        "question": "Does the library provide access to online journals?",
        "answer": "Available digital journals and databases are listed on the library website or portal. You may need to sign in with your college account.",
        "keywords": "e resources digital database research access",
    },
    {
        "category": "Hostel",
        "question": "How can I apply for hostel accommodation?",
        "answer": "Submit the hostel application using the college's housing process and meet the stated deadline. Contact the hostel office for availability.",
        "keywords": "dorm residence room housing application",
    },
    {
        "category": "Hostel",
        "question": "What are the hostel fees?",
        "answer": "Hostel charges depend on room type and the current academic year. Check the latest hostel fee notice or contact the hostel office.",
        "keywords": "accommodation rent dorm cost payment",
    },
    {
        "category": "Hostel",
        "question": "What documents are needed for hostel admission?",
        "answer": "Requirements vary, but may include student identification and completed housing forms. Confirm the current checklist with the hostel office.",
        "keywords": "dorm paperwork residence documents",
    },
    {
        "category": "Hostel",
        "question": "Are meals provided in the hostel?",
        "answer": "Meal availability and dining charges depend on the residence. Contact the hostel office for current facilities and meal-plan details.",
        "keywords": "mess food dining meal plan",
    },
    {
        "category": "Hostel",
        "question": "Who should I contact about a hostel maintenance problem?",
        "answer": "Report maintenance issues to the hostel warden or housing office and include your room number and a description of the problem.",
        "keywords": "repair broken plumbing electricity warden",
    },
    {
        "category": "Placements",
        "question": "Does the college have a placement or career services office?",
        "answer": "Check the college website for the placement or career services office. That team can share current employer events and student support.",
        "keywords": "jobs career recruitment employment cell",
    },
    {
        "category": "Placements",
        "question": "How do I register for campus placements?",
        "answer": "Follow placement registration instructions from the career services office, and keep your resume and student profile up to date.",
        "keywords": "campus recruitment sign up enroll",
    },
    {
        "category": "Placements",
        "question": "Which companies visit the college for placements?",
        "answer": "Recruiting employers change each year. Ask the placement office for the current list of participating organizations.",
        "keywords": "employers recruiters companies hiring organizations",
    },
    {
        "category": "Placements",
        "question": "Are internships available through the college?",
        "answer": "The placement office or your department can share current internship opportunities and explain how to apply.",
        "keywords": "internship work experience industrial training",
    },
    {
        "category": "Placements",
        "question": "How can I prepare for a placement interview?",
        "answer": "Use career services for interview practice, review the role requirements, and prepare examples of your projects and skills.",
        "keywords": "interview preparation resume aptitude job",
    },
    {
        "category": "Scholarships",
        "question": "What scholarships are available to students?",
        "answer": "GEHU lists merit-based academic scholarships and other concessions on its official scholarship page. Its admissions portal also advertises GECET scholarships up to 100% and a Uttarakhand-domicile fee concession. Eligibility and terms apply; verify current details at https://gehu.ac.in/dehradun/scholarships/ and https://apply.gehu.ac.in/",
        "keywords": "GEHU financial aid grants awards bursary provide offers offering",
    },
    {
        "category": "Scholarships",
        "question": "How can I apply for a scholarship?",
        "answer": "Follow the application instructions in the current scholarship notice and submit all required documents before its deadline.",
        "keywords": "apply funding financial assistance",
    },
    {
        "category": "Scholarships",
        "question": "What are the eligibility requirements for scholarships?",
        "answer": "Eligibility varies by scholarship and may consider academic performance, financial need, or other criteria. Read the specific scholarship notice.",
        "keywords": "qualify criteria merit need requirements",
    },
    {
        "category": "Scholarships",
        "question": "When is the scholarship application deadline?",
        "answer": "Each scholarship has its own deadline. Check the latest notice from the scholarship or student welfare office.",
        "keywords": "last date due application submit",
    },
    {
        "category": "Scholarships",
        "question": "How can I check my scholarship application status?",
        "answer": "Check the scholarship portal if available, or contact the office that administers the award with your application reference.",
        "keywords": "track award application progress",
    },
    {
        "category": "College Timings",
        "question": "What are the college's daily opening hours?",
        "answer": "Daily hours may vary by department, weekday, and holiday schedule. Check the college website or current campus notice.",
        "keywords": "campus opening closing time schedule",
    },
    {
        "category": "College Timings",
        "question": "What time do classes usually start?",
        "answer": "Class start times depend on your program and timetable. View your current schedule in the student portal.",
        "keywords": "lecture begin first class start time",
    },
    {
        "category": "College Timings",
        "question": "Is the college open on weekends?",
        "answer": "Weekend access varies by department and campus service. Check the latest college notice before visiting.",
        "keywords": "Saturday Sunday weekend working day",
    },
    {
        "category": "College Timings",
        "question": "Where can I find the academic calendar?",
        "answer": "The academic calendar is usually available on the college website or student portal and includes important semester dates.",
        "keywords": "term dates holidays events calendar schedule",
    },
]

# Regex tokenization and stemming use NLTK without requiring downloaded data.
tokenizer = RegexpTokenizer(r"[A-Za-z0-9]+")
stemmer = SnowballStemmer("english")
stop_words = set(ENGLISH_STOP_WORDS)


def preprocess_text(text):
    """Lowercase, tokenize, remove stop words, and stem a question with NLTK."""
    tokens = tokenizer.tokenize(text.lower())
    return " ".join(
        stemmer.stem(token) for token in tokens if token not in stop_words
    )


class FAQMatcher:
    """Build and query the TF-IDF index used to find the closest FAQ."""

    def __init__(self, faqs):
        self.faqs = faqs
        documents = [
            preprocess_text(f"{faq['question']} {faq['keywords']} {faq['keywords']}")
            for faq in faqs
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.faq_vectors = self.vectorizer.fit_transform(documents)

    def find_best_match(self, question):
        question_vector = self.vectorizer.transform([preprocess_text(question)])
        similarities = cosine_similarity(question_vector, self.faq_vectors).flatten()
        best_index = int(similarities.argmax())
        confidence = float(similarities[best_index])

        if confidence < MATCH_THRESHOLD:
            return {
                "answer": FALLBACK_ANSWER,
                "matched_question": None,
                "confidence": confidence,
            }

        faq = self.faqs[best_index]
        return {
            "answer": faq["answer"],
            "matched_question": faq["question"],
            "category": faq["category"],
            "confidence": confidence,
        }


faq_matcher = FAQMatcher(FAQS)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    """Validate a chat request and return its closest FAQ answer."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object containing a question."), 400

    question = payload.get("question")
    if not isinstance(question, str):
        return jsonify(error="The question must be text."), 400

    question = question.strip()
    if not question:
        return jsonify(error="Please enter a question."), 400
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify(
            error=f"Please keep your question under {MAX_QUESTION_LENGTH} characters."
        ), 400

    return jsonify(faq_matcher.find_best_match(question))


if __name__ == "__main__":
    app.run(port=5001)
