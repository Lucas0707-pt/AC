import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb

account = pd.read_csv (r'./transformed_files/account.csv', sep = ',')
card_dev = pd.read_csv (r'./transformed_files/card_dev.csv', sep = ',')
client = pd.read_csv (r'./transformed_files/client.csv', sep = ',')
disp = pd.read_csv (r'./transformed_files/disp.csv', sep = ',')
district = pd.read_csv (r'./transformed_files/district.csv', sep = ',')
loan_dev = pd.read_csv (r'./transformed_files/loan_dev.csv', sep = ',')
trans_dev = pd.read_csv (r'./transformed_files/trans_dev.csv', sep = ',', low_memory=False)
final = pd.read_csv(r'./joined_files/final_dataset.csv', sep = ',')
datasets = {}
datasets["account"] = account
datasets["card_dev"] = card_dev
datasets["client"] = client
datasets["disp"] = disp
datasets["district"] =district
datasets["loan_dev"] = loan_dev
datasets["trans_dev"] = trans_dev

#--------------------------------------------------------------------------------------------------------

corr = final.corr()
plt.figure(figsize=(25, 30))
mask = np.triu(np.ones_like(corr, dtype=np.bool))
heatmap = sb.heatmap(corr, vmin=-1, vmax=1, mask=mask, annot=True, cmap='BrBG', fmt='.2f')
heatmap.set_title('Correlation Heatmap', fontdict={'fontsize':12}, pad=12);
plt.savefig('img/correlation_heatmap.png')


exit()



#Outliner detection

#boxplot loan amount
plt.figure(figsize=(10, 6))
plt.boxplot(loan_dev["amount"], labels=["amount"])
plt.savefig("img/boxplot_loan_amount.png")
plt.show()

#boxplot loan duration
plt.figure(figsize=(10, 6))
plt.boxplot(loan_dev["duration"], labels=["duration"])
plt.savefig("img/boxplot_loan_duration.png")
plt.show()

#boxplot loan payments

plt.figure(figsize=(10, 6))
plt.boxplot(loan_dev["payments"], labels=["payments"])
plt.savefig("img/boxplot_loan_payments.png")
plt.show()


loan_range_status = {}

#loan acceptance by loan amount 

for (amount, status) in zip(loan_dev["amount"], loan_dev["status"]):
    index = int(amount/10000)*10000
    if index not in loan_range_status:
        loan_range_status[index] = [status]
    else:
        loan_range_status[index].append(status)
    
for key in loan_range_status:
    accepted = 0
    rejected = 0
    for status in loan_range_status[key]:
        if status == 1:
            accepted += 1
        else:
            rejected += 1
    loan_range_status[key] = [accepted, rejected]

loan_range_accepted = {}
loan_range_rejected = {}

for key in loan_range_status:
    loan_range_accepted[key] = loan_range_status[key][0]
    loan_range_rejected[key] = loan_range_status[key][1]

labels = sorted(loan_range_accepted.keys())
accepted = [loan_range_accepted[key] for key in labels]
rejected = [loan_range_rejected[key] for key in labels]
labels = [str(i) for i in labels]

plt.bar(labels, rejected, color='r', width=1.0, edgecolor='black')
plt.bar(labels, accepted, bottom=rejected, color='b', width=1.0, edgecolor='black')
plt.gca().xaxis.set_major_locator(plt.MultipleLocator(5))
plt.xticks(rotation=45)
plt.xlabel("Loan Amount")
plt.ylabel("Number of Loans")
plt.title("Loan Acceptance by Loan Amount")
plt.legend(["-1", "1"])
plt.tight_layout()
plt.savefig("img/loan_acceptance_by_loan_amount.png")
plt.show()






#Plots between district info and loan status
'''
account_district = account.merge(district, left_on='district_id', right_on='code ', how="left")
account_district = account_district.drop(columns=['district_id'])
loan_account_district = loan_dev.merge(account_district, left_on="account_id", right_on="account_id", how="left")                                     
loan_account_district.to_csv('./stats_files/loan_account_district.csv', index=False)

# Get the average loan sucess per region
old_district = pd.read_csv (r'./ficheiros_competicao_dev/district.csv', sep = ';', low_memory=False)
account_district = account.merge(old_district, left_on='district_id', right_on='code ', how="left")
loan_account_district = loan_dev.merge(account_district, left_on="account_id", right_on="account_id", how="left")
districts = {}

for index, row in loan_account_district.iterrows():
    loan_status = row['status']
    if (row['region'] in districts):
        district_list = districts[row['region']]
        if (loan_status ==  1):
            district_list[0] += 1
        district_list[1] += 1
        districts[row['region']] = district_list
    else:
        if (loan_status ==  1):
            districts[row['region']] = [1, 1]
        else:
            districts[row['region']] = [0, 1]

district_avg_loan_success = {}

for district in districts:
    district_list = districts[district]
    district_avg_loan_success[district] = (district_list[0] / district_list[1])*100

# plot histogram of average loan success per region

sorted_district_avg_loan_success = sorted(district_avg_loan_success.items(), key=lambda x: x[1], reverse=False)
districts = []
avg_loan_success = []
for district in sorted_district_avg_loan_success:
    districts.append(district[0])
    avg_loan_success.append(district[1])
plt.figure(figsize=(20,10))
plt.bar(districts, avg_loan_success, color='blue', edgecolor='black')
plt.xlabel("Districts")
plt.ylabel("Average Loan Success")
plt.title("Average Loan Success per District")
plt.tight_layout()
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
#plt.show()



loan_dev_account = loan_dev.merge(account, left_on='account_id', right_on='account_id', how="left")
#loan_dev_account.to_csv('./stats_files/loan_dev_account.csv', index=False)

#loan_dev_card_dev = loan_dev.merge(card_dev, left_on='district_id', right_on='code ', how="left")
loan_dev_disp = loan_dev.merge(disp, left_on='account_id', right_on='account_id', how="left")
loan_dev_disp_card_dev = loan_dev_disp.merge(card_dev, left_on='disp_id', right_on='disp_id', how="left")
#loan_dev_disp_card_dev.to_csv('./stats_files/loan_dev_disp_card_dev.csv', index=False)


#loan_dev_client  = loan_dev.merge(client, left_on='district_id', right_on='code ', how="left")
loan_dev_disp_client = loan_dev_disp.merge(client, left_on='client_id', right_on='client_id', how="left")
#loan_dev_disp_client.to_csv('./stats_files/loan_dev_disp_client.csv', index=False)


loan_dev_disp = loan_dev.merge(disp, left_on='account_id', right_on='account_id', how="left")
#loan_dev_disp.to_csv('./stats_files/loan_dev_disp.csv', index=False)


loan_dev_trans_dev = loan_dev.merge(trans_dev, left_on="account_id", right_on="account_id", how="left")
#loan_dev_trans_dev.to_csv('./stats_files/loan_dev_trans_dev.csv', index=False)

for key in datasets:
    print(datasets[key].describe())
    print(datasets[key].corr())
    plt.figure(figsize=(50, 20))
    corr = datasets[key].apply(lambda x: pd.factorize(x)[0]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    ax = sb.heatmap(corr, mask=mask, xticklabels=corr.columns, yticklabels=corr.columns, annot=True, linewidths=.2, cmap='coolwarm', vmin=-1, vmax=1)
    plt.savefig('img/plots/heatmaps/'+key+'.png')
    plt.clf()

#Plot comparing the issuance rate and loan

monthly_issuance = 0
total_monthly = 0
weekly_issuance = 0
total_weekly = 0
issuance_after_transaction = 0
total_after_transaction = 0

for index, row in loan_dev_account.iterrows():
    if (row[9] == 1):
        if (row[6] == 1):
            monthly_issuance += 1
        total_monthly += 1
    if (row[10] == 1):
        if (row[6] == 1):
            weekly_issuance += 1
        total_weekly += 1
    if (row[11] == 1):
        if (row[6] == 1):
            issuance_after_transaction += 1
        total_after_transaction += 1


print("percentage: ", monthly_issuance/total_monthly*100)
print("percentage: ", weekly_issuance/total_weekly*100)
print("percentage: ", issuance_after_transaction/total_after_transaction*100)

data = {'Monthly' : monthly_issuance/total_monthly*100, 
        'Weekly' : weekly_issuance/total_weekly*100,
        'After transaction' : issuance_after_transaction/total_after_transaction*100}

fig = plt.figure(figsize = (10,5))

plt.bar(range(len(data)), list(data.values()), align='center', color='blue', edgecolor='black')
plt.xticks(range(len(data)), list(data.keys()))
plt.ylabel('Percentage')
plt.title('Issuance rate and loan')
plt.xlabel("Type of issuance")
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().set_ylim(0, 100)
plt.show()
'''
#Plot comparing card type and loan
'''
classic_card_type = 0
total_classic_card_type = 0
junior_card_type = 0
total_junior_card_type = 0
gold_card_type = 0
total_gold_card_type = 0


old_loan_dev = pd.read_csv (r'./ficheiros_competicao_dev/loan_dev.csv', sep = ';', low_memory=False)
old_disp = pd.read_csv (r'./ficheiros_competicao_dev/disp.csv', sep = ';', low_memory=False)
old_card_dev = pd.read_csv (r'./ficheiros_competicao_dev/card_dev.csv', sep = ';', low_memory=False)

old_loan_dev_disp = old_loan_dev.merge(old_disp, left_on='account_id', right_on='account_id', how="left")
old_loan_dev_disp_card_dev = old_loan_dev_disp.merge(old_card_dev, left_on='disp_id', right_on='disp_id', how="left")

for index, row in old_loan_dev_disp_card_dev.iterrows():
    print(index)
    print(row)
    '''
'''
    #classic
    if (row[12] == 1):
        if (row[6] == 1):
            classic_card_type += 1
        total_classic_card_type += 1
    #junior
    if (row[13] == 1):
        if (row[6] == 1):
            junior_card_type += 1
        total_junior_card_type += 1
    #gold
    if (row[14] == 1):
        if (row[6] == 1):
            gold_card_type += 1
        total_gold_card_type += 1

print("percentage: ", classic_card_type/total_classic_card_type*100)
print("percentage: ", junior_card_type/total_junior_card_type*100)
print("percentage: ", gold_card_type/total_gold_card_type*100)
print("total: ", total_classic_card_type + total_junior_card_type + total_gold_card_type)
'''

'''
ser = loan_dev.groupby('status')['status'].count()
ser = ser.sort_values(ascending=False)
ser = ser.iloc[[0,1]]

fig = plt.figure()
ax = fig.add_subplot(111)

ax.pie(ser.values, labels=['Successful', 'Unsuccessful'], startangle=90, autopct=lambda x:int(x/100.*ser.sum()+0.1), pctdistance=0.8, counterclock=False)
ax.legend()
plt.axis('equal')
plt.title('Loan Status Distribution', y=1.05, fontsize=20)
fig.set_size_inches(15, 5)
plt.savefig("img/loan_status_distribution.png")

'''


'''
loan_copy = loan_dev.astype({'status': str})
loan_copy['status'] = loan_copy['status'].replace(['1.0','-1.0'],['Unsuccessful Loan','Successful Loan'])
loan_copy = loan_copy.groupby(['duration', 'status'])['status'].count().unstack().fillna(0)
plt.rcParams["figure.figsize"] = (15,10)
loan_copy.plot(kind='bar', stacked=True)
plt.title("Loan duration and loan success", fontdict={'fontsize': 14, 'fontweight': 'bold'})
plt.savefig("img/duration_success.png")        
#plt.show()



plt.scatter(loan_dev['duration'], loan_dev['status'])
plt.title("Correlation between loan duration and loan success", fontdict={'fontsize': 14, 'fontweight': 'bold'})
plt.ylabel('status');
plt.xlabel('duration');
plt.savefig("img/corr_duration_success.png")
#plt.show()
    
    
corr_dur_st = np.corrcoef(loan_dev['duration'], loan_dev['status'])
print(corr_dur_st)


plt.scatter(loan_dev['amount'], loan_dev['status'])
plt.title("Correlation between loan amount and loan success", fontdict={'fontsize': 14, 'fontweight': 'bold'})
plt.ylabel('status');
plt.xlabel('amount');
plt.savefig("img/corr_duration_success.png")
#plt.show()
    
    
corr_dur_st = np.corrcoef(loan_dev['amount'], loan_dev['status'])
print(corr_dur_st)


old_loan_dev =  pd.read_csv (r'./ficheiros_competicao_dev/loan_dev.csv', sep = ';', low_memory=False)
plt.scatter(old_loan_dev['duration'], old_loan_dev['amount'])
plt.title("Correlation between loan duration and loan amount", fontdict={'fontsize': 14, 'fontweight': 'bold'})
plt.ylabel('amount');
plt.xlabel('duration');
plt.savefig("img/corr_duration_amount.png")
#plt.show()

corr_dur_amt = np.corrcoef(loan_dev['duration'], loan_dev['amount'])
print(corr_dur_amt)

'''

'''
old_trans_dev = pd.read_csv (r'./ficheiros_competicao_dev/trans_dev.csv', sep = ';', low_memory=False)

old_trans_dev.isnull().sum().plot(kind='bar', figsize=(18,8), fontsize=14,);
plt.title("Number of null variables per collumn", fontdict={'fontsize': 14, 'fontweight': 'bold'})
plt.ylabel('Null values');
plt.savefig("img/null_values_transactions.png")
print(old_trans_dev["operation"].value_counts())
print('Null values: ' + str(old_trans_dev.operation.isnull().sum()))
print()
print(old_trans_dev.k_symbol.value_counts())
print('Null values: ' + str(old_trans_dev.k_symbol.isnull().sum()))
print()
print(old_trans_dev.type.value_counts())
print('Null values: ' + str(old_trans_dev.type.isnull().sum()))
print()


old_district = pd.read_csv (r'./ficheiros_competicao_dev/district.csv', sep = ';', low_memory=False)

# Null values for each attribute of district
#THIS IS WRONG
print(old_district.columns)
#old_district.isnull().sum().plot(kind='bar', figsize=(18,8), fontsize=14,);
#plt.title("Number of null variables per collumn", fontdict={'fontsize': 14, 'fontweight': 'bold'})
#plt.ylabel('Null values');
#plt.savefig("img/null_values_districts.png")
#df.loc[(df['col1'] == value) & (df['col2'] < value)]

# Null values for each attribute
card_dev.isnull().sum().plot(kind='bar', figsize=(18,8), fontsize=14,);
plt.title("Number of null variables per collumn", fontdict={'fontsize': 14, 'fontweight': 'bold'})
plt.ylabel('Null values');
plt.savefig("img/null_values_card.png")
'''