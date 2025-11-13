import pandas as pd
import numpy as np

import warnings
warnings.filterwarnings('ignore')

account = pd.read_csv(r'./transformed_files/account.csv', sep=',')
card_dev = pd.read_csv(r'./transformed_files/card_comp.csv', sep=',')
client = pd.read_csv(r'./transformed_files/client.csv', sep=',')
disp = pd.read_csv(r'./transformed_files/disp.csv', sep=',')
district = pd.read_csv(r'./transformed_files/district.csv', sep=',')
loan_dev = pd.read_csv(r'./transformed_files/loan_comp.csv', sep=',')
trans_dev = pd.read_csv(
    r'./transformed_files/trans_comp.csv', sep=',', low_memory=False)


# to-do: ficar com uma row por account_id em trans_dev
# to-do: ficar com uma row por account_id
# to-do: depois dos outros 2 passos, dar merge para ter 1 row por account_id com tudo


final = pd.merge(account, disp, left_on='account_id',
                 right_on='account_id', how="inner")

final.rename(columns={"date": "account_date_creation",
             "district_id": "account_district"}, inplace=True)
disponent_account = final["account_id"].value_counts()-1
final["disponent_account"] = final.apply(
    lambda row: disponent_account[row["account_id"]], axis=1)
final["disponent_account"] = final["disponent_account"].astype(int)
final.drop(final[final["type"] == "DISPONENT"].index, inplace=True)
final.drop(["type"], axis=1, inplace=True)


final = final.merge(client, left_on='client_id',
                    right_on='client_id', how="left")
final.rename(columns={"gender": "client_gender",
             "district_id": "client_district"}, inplace=True)

final.drop(["client_id"], axis=1, inplace=True)

final = final.merge(district, left_on='client_district',
                    right_on='district_id', how="inner")
final.drop(["district_id"], axis=1, inplace=True)
final.drop(["client_district"], axis=1, inplace=True)

final = final.merge(loan_dev, left_on='account_id',
                    right_on='account_id', how="right")
final.rename(columns={"date": "loan_date",
             "status": "loan_status"}, inplace=True)

final = final.merge(card_dev, left_on='disp_id',
                    right_on='disp_id', how="left", suffixes=["_card", ""])

final.rename(columns={"type": "card_type",
             "issued": "card_issue_date"}, inplace=True)
final.drop(["disp_id"], axis=1, inplace=True)
final.drop(["card_id"], axis=1, inplace=True)


def check_date():
    useless = []
    for id, loan_row in loan_dev.iterrows():
        account_id = loan_row['account_id']
        temp = trans_dev[trans_dev['account_id'] == account_id]
        for id2, trans_row in temp.iterrows():
            if trans_row['date'] > loan_row['date']:
                useless.append(trans_row)
    return useless



# mean_balance since loan
# min_balance max balance


temp_balance = pd.DataFrame(columns=["account_id",
                                     "balance_min",
                                     "balance_max",
                                     "balance_mean"])

div_by_accounts = trans_dev.groupby("account_id")
for id, account in div_by_accounts:
    balance = account["balance"]
    temp_balance = temp_balance.append({
        "account_id": id,
        "balance_min": balance.min(),
        "balance_max": balance.max(),
        "balance_mean": balance.mean()},  ignore_index=True)
temp_balance.fillna(0.0, inplace=True)
final = pd.merge(final, temp_balance, left_on='account_id',
                 right_on='account_id', how="left")

temp_recent_balance = pd.DataFrame(columns=["account_id",
                                            "recent_balance"])


accounts = trans_dev["account_id"].unique()
for acc in accounts:
    temp = trans_dev[trans_dev['account_id'] == acc]
    temp.sort_values(by='date', ascending=False, inplace=True)
    recent_balance = temp["balance"].iloc[0]
    temp_recent_balance = temp_recent_balance.append({ "account_id": acc,"recent_balance":recent_balance},  ignore_index=True)

final = pd.merge(final, temp_recent_balance, left_on='account_id',
                 right_on='account_id', how="left")


# account age at loan time
# client age at loan_init
final[['account_date_creation','birth_date','card_issue_date','loan_date']] = final[['account_date_creation','birth_date','card_issue_date','loan_date']].apply(pd.to_datetime)
final['account_age_at_loan'] = (final['loan_date'] - final['account_date_creation']) / np.timedelta64(1, 'D')
final['client_age_at_loan'] = (final['loan_date'] - final['birth_date']) / np.timedelta64(1, 'Y')
final.drop(["account_district","account_id","account_date_creation","birth_date","card_issue_date","loan_date"], axis=1, inplace=True)

account_dummies = pd.get_dummies(final["frequency"])
card_dummies = pd.get_dummies(final["card_type"])
region_dummies = pd.get_dummies(final["region"])
final_copy = final.copy()

final_copy = pd.concat([final_copy, account_dummies], axis=1)
final_copy = pd.concat([final_copy, card_dummies], axis=1)
final_copy = pd.concat([final_copy, region_dummies], axis=1)
final_copy.drop(["card_type","frequency","region"], axis=1, inplace=True)
#final_copy.to_csv('./joined_files/final_with_card_with_dummies.csv', index=False)
#final.to_csv('./joined_files/final_with_card_without_dummies.csv', index=False)
final.drop(["card_type"], axis=1, inplace=True)
final_copy = final.copy()
final_copy = pd.concat([final_copy, account_dummies], axis=1)
final_copy = pd.concat([final_copy, region_dummies], axis=1)
final_copy.drop(["frequency","region"], axis=1, inplace=True)
final_copy.to_csv('./joined_files/final_test.csv', index=False)
#final.to_csv('./joined_files/final_without_card_without_dummies.csv', index=False)
