from flask import Flask, render_template, request
import pickle
import numpy as np

app=Flask(__name__)

model=pickle.load(open('salesmodel.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    Item_Weight = float(request.form['Item_Weight'])

    Item_Fat_Content = int(request.form['Item_Fat_Content'])

    Item_Visibility = float(request.form['Item_Visibility'])

    Item_Type = int(request.form['Item_Type'])

    Item_MRP = float(request.form['Item_MRP'])

    Outlet_Establishment_Year = int(
        request.form['Outlet_Establishment_Year']
    )

    Outlet_Size = int(request.form['Outlet_Size'])

    Outlet_Location_Type = int(
        request.form['Outlet_Location_Type']
    )
    Item_Identifier = int(request.form['Item_Identifier'])

    Outlet_Identifier = int(request.form['Outlet_Identifier'])
    Outlet_Type = int(request.form['Outlet_Type'])


    features = np.array([[
        Item_Weight,
        Item_Identifier,
        Item_Fat_Content,
        Item_Visibility,
        Outlet_Identifier,
        Item_Type,
        Item_MRP,
        Outlet_Establishment_Year,
        Outlet_Size,
        Outlet_Location_Type,
        Outlet_Type
        ]])
    prediction = model.predict(features)

    return render_template('result.html',
                           prediction_text=
                           f"Sales: {prediction[0]}")

if __name__ == '__main__':
     app.run(debug=True)
