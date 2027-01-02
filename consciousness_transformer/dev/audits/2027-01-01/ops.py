import sys,talk as K
t=K.Talk(remembers=False); k=int(sys.argv[1])
T=[("and",["Bob and Ann are in the garden."],"Is Ann in the garden?","yes"),("or",["Bob is in the garden or in the kitchen."],"Is Bob in the garden?","maybe"),("if",["If it rains, Bob is sad.","It rains."],"Is Bob sad?","yes"),("if (not so)",["If it rains, Bob is sad.","It does not rain."],"Is Bob sad?","not yes"),
("all",["All birds are loud.","Rio is a bird."],"Is Rio loud?","yes"),("some",["Some birds are loud.","Rio is a bird."],"Is Rio loud?","maybe"),("no",["No birds are loud.","Rio is a bird."],"Is Rio loud?","no"),("only",["Only Ann has a key."],"Does Bob have a key?","no"),
("because",["Bob is sad because he lost his dog."],"Why is Bob sad?","lost dog"),("more than",["Bob is taller than Ann."],"Who is taller?","Bob"),("more than (turned)",["Bob is taller than Ann."],"Is Ann taller than Bob?","no"),("before",["Bob ate before Ann slept."],"Who ate first?","Bob"),
("was",["Bob was a nurse.","Bob is a teacher now."],"What is Bob?","teacher"),("was (asked)",["Bob was a nurse.","Bob is a teacher now."],"What was Bob?","nurse"),("will",["Bob will go to the store tomorrow."],"Is Bob in the store?","not yes"),("can",["Bob can swim."],"Can Bob swim?","yes"),("cannot",["Bob cannot swim."],"Can Bob swim?","no"),
("too",["Bob likes cats.","Ann likes cats too."],"Who likes cats?","both"),("same",["Ann's car is the same color as Bob's car.","Bob's car is red."],"What color is Ann's car?","red"),("lost",["Bob had a key.","Bob lost the key."],"Does Bob have the key?","no"),("gave",["Bob had a key.","Bob gave the key to Ann."],"Who has the key?","Ann"),("need",["Bob needs a key."],"Does Bob have a key?","no"),("want",["Bob wants a dog."],"Does Bob have a dog?","not yes"),("two",["Bob has two dogs."],"How many dogs does Bob have?","two"),("except",["Everyone except Bob is happy.","Ann is here."],"Is Bob happy?","no"),("except2",["Bob likes all animals but cats."],"Does Bob like cats?","no")]
for n,told,q,w in T[k::2]:
    t.new(); [t.hear(x) for x in told]; t.hear(q)
    try: r=t.reply()
    except Exception as e: r=repr(e)[:50]
    print("OP",n,"|"," ".join(told),"|",q,"->",r,"| should:",w,flush=True)
