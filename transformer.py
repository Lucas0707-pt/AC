import pandas as pd

account = pd.read_csv (r'./ficheiros_competicao_dev/account.csv', sep = ';')
card = pd.read_csv (r'./ficheiros_competicao_dev/card_dev.csv', sep = ';')
client = pd.read_csv (r'./ficheiros_competicao_dev/client.csv', sep = ';')
disp = pd.read_csv (r'./ficheiros_competicao_dev/disp.csv', sep = ';')
district = pd.read_csv (r'./ficheiros_competicao_dev/district.csv', sep = ';')
loan_dev = pd.read_csv (r'./ficheiros_competicao_dev/loan_dev.csv', sep = ';')
trans_dev = pd.read_csv (r'./ficheiros_competicao_dev/trans_dev.csv', sep = ';', low_memory=False)

# Only trans_dev has null values in columns ['k_symbol', 'bank', 'account', 'operation']
account.info()
card.info()
client.info()
disp.info()
district.info()
loan_dev.info()
trans_dev.info()

# convert date to a better format
loan_dev['date'] = pd.to_datetime(loan_dev['date'], format='%y%m%d')
loan_dev.to_csv('./transformed_files/loan_dev.csv', index=False)


#disp = disp.rename(columns={"type":"owner"})
#disp['owner'] = disp.apply(lambda row: int(row['owner']=='OWNER'), axis=1)
disp.to_csv('./transformed_files/disp.csv', index=False)


# fix missing values

unemploymant_avg_95 = 0
unemploymant_avg_96 = 0
unemploymant_total_95 = 0
unemploymant_total_96 = 0

crimes_avg_95 = 0
crimes_avg_96 = 0
crimes_total_95 = 0
crimes_total_96 = 0

for index, row in district.iterrows():
    if (row["unemploymant rate \'95 "] != '?'):
        unemploymant_avg_95 += float(row["unemploymant rate \'95 "])
        unemploymant_total_95 += 1
    if (row["unemploymant rate \'96 "] != '?'):
        unemploymant_avg_96 += float(row["unemploymant rate \'96 "])
        unemploymant_total_96 += 1
    if (row["no. of commited crimes \'95 "] != '?'):
        crimes_avg_95 += float(row["no. of commited crimes \'95 "])
        crimes_total_95 += 1
    if (row["no. of commited crimes \'96 "] != '?'):
        crimes_avg_96 += float(row["no. of commited crimes \'96 "])
        crimes_total_96 += 1
    

unemploymant_avg_95 /= unemploymant_total_95
unemploymant_avg_96 /= unemploymant_total_96
unemploymant_difference = unemploymant_avg_96 - unemploymant_avg_95

crimes_avg_95 /= crimes_total_95
crimes_avg_96 /= crimes_total_96
crimes_difference = crimes_avg_96 - crimes_avg_95


#update missing values
for index, row in district.iterrows():
    if (row["unemploymant rate \'95 "] == '?'):
        district.at[index, "unemploymant rate \'95 "] = district.at[index, "unemploymant rate \'96 "] - unemploymant_difference
    if (row["unemploymant rate \'96 "] == '?'):
        district.at[index, "unemploymant rate \'96 "] = district.at[index, "unemploymant rate \'95 "] + unemploymant_difference
    if (row["no. of commited crimes \'95 "] == '?'):
        district.at[index, "no. of commited crimes \'95 "] = round(district.at[index, "no. of commited crimes \'96 "] - crimes_difference)
    if (row["no. of commited crimes \'96 "] == '?'):
        district.at[index, "no. of commited crimes \'96 "] = round(district.at[index, "no. of commited crimes \'95 "] + crimes_difference)

#remove columns and add difference
for index, row in district.iterrows():
    district.at[index, "unemploymant rate difference"] = round(float(row["unemploymant rate \'96 "]) - float(row["unemploymant rate \'95 "]), 3)
    district.at[index, "no. of commited crimes difference"] = round(float(row["no. of commited crimes \'96 "]) - float(row["no. of commited crimes \'95 "]), 3)

district.drop(columns=["unemploymant rate \'96 "],inplace=True)
district.drop(columns=["no. of commited crimes \'96 "],inplace=True)


# column's names have some extra spaces in the end
district = district.rename(columns=lambda x: x.strip()) 
# ignore column name   
district = district.drop(columns=['name'])
# this 2 columns are the only with numerical values that have object type, so some values are not num
# after finding the problem we swap values (we assume that the best option is to get the value from the next year)

district["unemploymant rate '95"].astype(str).astype(float)
district["no. of commited crimes '95"].astype(str).astype(int)

district.rename(columns = {'code':'district_id'}, inplace = True)
district.to_csv('transformed_files/district.csv', index=False)

# check if the third digit is higher than 4, meaning it is a woman
client['gender'] = client.apply(lambda row: int(row['birth_number']//1000%10>4), axis=1)
# delete the woman indicator
client.loc[client['birth_number']//1000%10>4, 'birth_number'] = client['birth_number'] - 5000
# convert date to a better format
client['birth_date'] = pd.to_datetime(client['birth_number'], format='%y%m%d')
# some dates were converted to future dates, so we need to substract 100
#TODO
client['birth_date'] = client['birth_date'].mask(client['birth_date'].dt.year > 2000, 
                                         client['birth_date'] - pd.offsets.DateOffset(years=100))
#useless column
client = client.drop(columns="birth_number", axis=1)
client.to_csv('./transformed_files/client.csv', index=False)



#account_dummies = pd.get_dummies(account["frequency"])
#account = account.drop(columns=['frequency'])

# convert date to a better format
account['date'] = pd.to_datetime(account['date'], format='%y%m%d')
account.to_csv('./transformed_files/account.csv', index=False)




#card_dummies = pd.get_dummies(card["type"])
#card = card.drop(columns=['type'])

# convert date to a better format
card['issued'] = pd.to_datetime(card['issued'], format='%y%m%d')
card.to_csv('./transformed_files/card_dev.csv', index=False)



#trans_dev_dummies = pd.get_dummies(trans_dev["operation"])
#trans_dev = trans_dev.drop(columns=['operation'])


# convert date to a better format
trans_dev['date'] = pd.to_datetime(trans_dev['date'], format='%y%m%d')
# drop columns with most null values
trans_dev = trans_dev.drop(['bank', 'account', 'k_symbol'], axis=1)
# any type of withdrawal is considerer a withdrawal
trans_dev['type'] = trans_dev.apply(lambda row: 'withdrawal' if row['type']=='withdrawal in cash' else row['type'] , axis = 1)
# if the type is a withdrawal the amount is negative
trans_dev['amount'] = trans_dev.apply(lambda row: row["amount"]*-1 if row['type']=='withdrawal' else abs(row["amount"]) , axis = 1)
trans_dev.to_csv('./transformed_files/trans_dev.csv', index=False)






'''

client['gender'] = client.apply(lambda row: int(row['birth_number']//1000%10>4), axis=1)
client.loc[client['birth_number']//1000%10>4, 'birth_number'] = client['birth_number'] - 5000
client.to_csv('./transformed_files/client.csv', index=False)




account['monthly issuance'] = account.apply(lambda row: int(row['frequency']=='monthly issuance'), axis=1)
account['weekly issuance'] = account.apply(lambda row: int(row['frequency']=='weekly issuance'), axis=1)
account['issuance after transaction'] = account.apply(lambda row: int(row['frequency']=='issuance after transaction'), axis=1)
account['date'] = pd.to_datetime(account['date'], format='%y%m%d')
account = account.drop(columns=['frequency'])
account.to_csv('./transformed_files/account.csv', index=False)


card['classic'] = card.apply(lambda row: int(row['type']=='classic'), axis=1)
card['junior'] = card.apply(lambda row: int(row['type']=='junior'), axis=1)
card['gold'] = card.apply(lambda row: int(row['type']=='gold'), axis=1)
card['issued'] = pd.to_datetime(card['issued'], format='%y%m%d')
card = card.drop(columns=['type'])
card.to_csv('./transformed_files/card_dev.csv', index=False)


trans_dev['credit in cash'] = trans_dev.apply(lambda row: int(row['operation']=='credit in cash'), axis=1)
trans_dev['withdrawal in cash'] = trans_dev.apply(lambda row: int(row['operation']=='withdrawal in cash'), axis=1)
trans_dev['collection from another bank'] = trans_dev.apply(lambda row: int(row['operation']=='collection from another bank'), axis=1)
trans_dev = trans_dev.drop(columns=['operation'])
trans_dev['date'] = pd.to_datetime(trans_dev['date'], format='%y%m%d')

trans_dev['type'] = trans_dev.apply(lambda row: 'withdrawal' if row['type']=='withdrawal in cash' else row['type'] , axis = 1)
trans_dev['type'] = trans_dev.apply(lambda row: int(row['type']=='credit'), axis=1)
trans_dev = trans_dev.rename(columns={"type":"credit:1/withdrawal:0"})
trans_dev.to_csv('./transformed_files/trans_dev.csv', index=False)
'''