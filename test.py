# while True:
#     cont = input()
#     response = client.chat.completions.create(
#         model=os.environ["MODEL_NAME"],
#         messages=[{"role": "system", "content": ""}, {"role": "user", "content": cont}]
#     )
#     print(response.choices[0].message.content)