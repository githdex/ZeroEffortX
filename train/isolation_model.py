import os
import glob
import pandas as pd

HERE=os.path.dirname(os.path.abspath(__file__))                                         # ye ek variable HERE hai  jo kisi file ka path bata sakta hai bas end me file name batana hoga
files=sorted(glob.glob(os.path.join(HERE,"flight_train_*.csv")))                        #yaha HERE aur file ko join kar diya hai,ye sari 8 csv files ka path store kar raha hai
data=[]                                                                                 #abhi tak hamare pass sirf csv file ka path tha ab hum iss data list me sabhi file ko one by one append karenge


for file in files:                                                                      #ek loop hai jo sari files wali path pe jayega
    df=pd.read_csv(file)                                                                #ye each path pe jakar data ko read karega aur df varible me pandas dataframe banayega
    df['flight_id']=os.path.basename(file)                                              #ab hum har row me ek naya column add karenge ki vo row kis file ka hai for example flight_train_01 agar isse dekhana hai  to baki ka ko comment out karo fir df ko print karaolo
    data.append(df)                                                                     #ab yaha hum sare dataframe ko ek ek karke data list me add kar denge


final_df=pd.concat(data,ignore_index=True)                                              #ab hum is data jo list format me hai usse concatenate karke pandas dataframe banayenge ,ignore_index true ka matlab hai har bar sure ek index na de
print("Combined dataset",final_df.shape)
print(final_df.head())


final_df=final_df.dropna(subset=['is_anomaly']).copy()                                   #isse jis row me is_anomaly wala col me value nahi hoga wo row delete ho jayega
final_df=final_df[final_df['is_anomaly'].isin([0,1])].copy()                             #isse ab final_df me wo hi rows rah jayengi jisme is-anomaly wale col ka value 0 ya 1 hoga
X=final_df.drop(columns=['timestamp','is_anomaly','flight_id'])                          #ab hum input aur output column ko alag kar rahe hai yaha x me vahi timestamp , flight_id aur is_anomaly wale col ko hata diya gaya hai 
X=X.select_dtypes(include='number')                                                      #yaha ussi row ko liya jisme values numerical ho
Y=final_df['is_anomaly'].astype(int)                                                     #ab yaha y ko agal kar diya hai aur uska tpye int rakha kyuki vo ya to 0 hoga ya 1 
groups=final_df['flight_id']                                                             #ab yaha grouping ki gayi  hai same flight id wale row  ko ek group me rakha gaya hai total 8 group hai,iska main use hai ki ek hi csv ka data train aur test dono me galti se na jaye
                                       


print("\nTargetDistribution")                                                            #in do line ka use hai ye dekhana ki kitni rows bachi hai ye sab karne ke bad 
print(Y.value_counts())                                                                  #total 4798 rows bachi hai  jisme se 1400 anomaly aur  3398 normal rows hai

# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================

from sklearn.model_selection import GroupShuffleSplit
splitter=GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=23)                    #yaha hum 8 me se koi 6 group training ke liye select kar lenge 
train_idx,test_idx=next(splitter.split(X,Y,groups))                                      #ye rows ko train aur test me divide karenge lekin same group ke rows ko train me ya test me rakhenge kyuki same group ke rows similar hote hai agar ke kisi group ka ek row train me chala gaya aur dusara test me to model almost same sa data pa jayega aur data pe accurate prediction karge 


X_train=X.iloc[train_idx]                                                                #ab yaga ek in index ka use karke x_train ,x_test,y_train ,y_test nikal lenge 
X_test=X.iloc[test_idx]
Y_train=Y.iloc[train_idx]
Y_test=Y.iloc[test_idx]

print("\ntraining rows:",len(X_train))
print("\ntesting rows:",len(X_test))

if Y_test.nunique()<2:                                                                   #agar galti se Y_test me 0 ya 1 me se koi hai hi nahi to random_state ko mannual change kar denge jisse koi  aur possible selection ho
    raise ValueError("test set has only one class.Try a different random_state")



X_train_normal=X_train[Y_train==0]                                                       #yaha bass unhi rows ko lenge jisme anomaly nahi  kyuki isolation forest unsupervised learning hai ye trend samaj lega ki value kaisi hai aur agar koi new doge to batayega ki  value match kar rahi hai ya nahi 
print("\ntotal no of training rows:",len(X_train))
print("total no of normal rows:",len(X_train_normal))
print("\ntotal no of anomaly rows:",len(X_train)-len(X_train_normal))

# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


model=Pipeline([("imputer",SimpleImputer(strategy="median")),("detector",IsolationForest(n_estimators=200,contamination=0.01,random_state=42,n_jobs=-1))])      # yaha pipeline banaya hu
print(model)



model.fit(X_train_normal)                                                                  #model training
print("model trained successfull!")    



raw_pred=model.predict(X_test)                                                             #isolation forest anomaly ko -1 aur normal ko +1 bolata hai 
Y_pred=(raw_pred==-1).astype(int)                                                          #yaha hum -1 ko 1 aur 1 ko 0 kar denge jo hamare data se match ho jayega 
print("\nraw prediction:",raw_pred[:10])                                                   #first 10 predicted value print kar raha hu, pred value me se 
print("\ny prediction:",Y_pred[:10])                                                       #first 10 predicted value print kar raha hu ,real test data ka
print("\nrow flaged as anomaly",Y_test.sum())                                              #sum nikal raha hu ki kitne to anomaly hai kyuki jitna anomaly hoga utne 1 honge
print("\nactual anomaly rows",Y_test.sum())                                                #total actual anomaly nikal raha hu compair karne ke liye 

# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================

from sklearn.metrics import classification_report , confusion_matrix                        #ye sab to pata hi hoga ki  ye bhi  batana padhega!
print("Confusion Matrix:")
print(confusion_matrix(Y_test,Y_pred))
print("Classification Report:")
print(classification_report(Y_test,Y_pred,zero_division=0))                                 #zeor_division ka matlab to muje bhi nahi pata search karke dekh lo

import joblib
joblib.dump(model,os.path.join('HERE',"flight_isolation_forest.pkl"))                       #ye model ko pickel kar dega bar ke kahi use kar sakte hai  os ka use hai path batana ki model kaha save hai
print("model saved successfully!")                  

# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================
# =====================================================================================================================================================================================================================================================================================================================================================================================

