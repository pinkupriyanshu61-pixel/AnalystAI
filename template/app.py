from flask import Flask, render_template

app = Flask(__name__)


# -----------------------------
# HOME PAGE
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# EXPLORE PAGE
# -----------------------------
@app.route("/explore")
def explore():
    return render_template("explore.html")


# -----------------------------
# ABOUT PAGE
# -----------------------------
@app.route("/about")
def about():
    return render_template("about.html")


# -----------------------------
# CONTACT PAGE
# -----------------------------
@app.route("/contact")
def contact():
    return render_template("contact.html")


# -----------------------------
# HELP PAGE
# -----------------------------
@app.route("/help")
def help_page():
    return render_template("help.html")


# -----------------------------
# PRICING PAGE
# -----------------------------
@app.route("/pricing")
def pricing():
    return render_template("pricing.html")


# -----------------------------
# RESOURCES PAGE
# -----------------------------
@app.route("/resources")
def resources():
    return render_template("resources.html")


# -----------------------------
# RUN SERVER
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)